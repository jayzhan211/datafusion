// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::fmt::{self, Formatter};
use std::sync::Arc;

use arrow::datatypes::TimeUnit;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_common::{Result, internal_err};
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_scan_config::{FileScanConfig, FileScanConfigBuilder};
use datafusion_datasource::file_stream::FileOpener;
use datafusion_datasource::morsel::Morselizer;
use datafusion_datasource::source::DataSourceExec;
use datafusion_datasource::{PartitionedFile, TableSchema};
use datafusion_datasource_parquet::DefaultParquetFileReaderFactory;
use datafusion_datasource_parquet::schema_coercion::dictionary_reads_enabled;
use datafusion_datasource_parquet::source::ParquetSource;
use datafusion_execution::memory_pool::MemoryPool;
use datafusion_physical_expr::EquivalenceProperties;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr_adapter::DefaultPhysicalExprAdapterFactory;
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use datafusion_physical_expr_common::sort_expr::PhysicalSortExpr;
use datafusion_physical_plan::filter_pushdown::FilterPushdownPropagation;
use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_physical_plan::sort_pushdown::SortOrderPushdownResult;
use datafusion_physical_plan::{DisplayFormatType, ExecutionPlan};
use object_store::ObjectStore;

use crate::opener::{ParquetMorselizer, build_virtual_columns_state};

/// A [`ParquetSource`] that opens files with this crate's planner.
#[derive(Clone, Debug)]
pub struct VendoredParquetSource {
    inner: ParquetSource,
}

impl VendoredParquetSource {
    pub fn new(inner: ParquetSource) -> Self {
        Self { inner }
    }

    /// `inner` is what a [`ParquetSource`] method returned as its updated self.
    fn rewrap(inner: Arc<dyn FileSource>) -> Arc<dyn FileSource> {
        match inner.downcast_ref::<ParquetSource>() {
            Some(source) => Arc::new(Self::new(source.clone())),
            None => inner,
        }
    }
}

impl FileSource for VendoredParquetSource {
    fn create_file_opener(
        &self,
        _object_store: Arc<dyn ObjectStore>,
        _base_config: &FileScanConfig,
        _partition: usize,
    ) -> Result<Arc<dyn FileOpener>> {
        internal_err!("VendoredParquetSource only supports the Morsel API")
    }

    fn create_morselizer(
        &self,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        partition: usize,
    ) -> Result<Box<dyn Morselizer>> {
        let source = &self.inner;
        let options = &source.table_parquet_options().global;
        let predicate = source.filter();
        let table_schema = source.table_schema().clone();
        let virtual_state = build_virtual_columns_state(
            table_schema.virtual_columns(),
            table_schema.file_schema(),
            predicate.as_ref(),
            options.pushdown_filters,
        )?;

        Ok(Box::new(ParquetMorselizer {
            partition_index: partition,
            projection: source.projection().expect("always set").clone(),
            batch_size: source.batch_size.expect("set before opening the scan"),
            limit: base_config.limit,
            preserve_order: base_config.preserves_file_order(),
            predicate,
            table_schema,
            metadata_size_hint: source.metadata_size_hint,
            metrics: source.metrics().clone(),
            parquet_file_reader_factory: source
                .parquet_file_reader_factory()
                .cloned()
                .unwrap_or_else(|| {
                    Arc::new(DefaultParquetFileReaderFactory::new(object_store))
                }),
            schema_provider: source.schema_provider.clone(),
            pushdown_filters: options.pushdown_filters,
            reorder_filters: options.reorder_filters,
            force_filter_selections: options.force_filter_selections,
            enable_page_index: options.enable_page_index,
            enable_bloom_filter: options.bloom_filter_on_read,
            enable_row_group_stats_pruning: options.pruning,
            coerce_int96: options.coerce_int96.map(TimeUnit::from),
            coerce_int96_tz: options
                .coerce_int96_tz
                .as_ref()
                .map(|tz| Arc::from(tz.as_str())),
            #[cfg(feature = "parquet_encryption")]
            file_decryption_properties: source
                .table_parquet_options()
                .crypto
                .file_decryption
                .clone()
                .map(datafusion_common::encryption::FileDecryptionProperties::try_from)
                .transpose()?
                .map(Arc::new),
            expr_adapter_factory: base_config
                .expr_adapter_factory
                .clone()
                .unwrap_or_else(|| Arc::new(DefaultPhysicalExprAdapterFactory)),
            #[cfg(feature = "parquet_encryption")]
            encryption_factory: source.encryption_factory.clone().map(|factory| {
                let options = &source.table_parquet_options().crypto.factory_options;
                (factory, options.clone())
            }),
            max_predicate_cache_size: options.max_predicate_cache_size,
            max_in_list_size: options.max_in_list_size,
            enable_rle_to_dictionary: dictionary_reads_enabled(
                options.enable_rle_to_dictionary,
                options.dictionary_read_max_distinct_values,
            ),
            row_group_range_assignment: options.row_group_range_assignment,
            reverse_row_groups: source.reverse_row_groups,
            reverse_rows: source.reverse_rows,
            memory_pool: source.memory_pool.clone(),
            sort_order_for_reorder: source.sort_order_for_reorder.clone(),
            virtual_state,
        }))
    }

    fn reorder_files(&self, files: Vec<PartitionedFile>) -> Vec<PartitionedFile> {
        self.inner.reorder_files(files)
    }

    fn table_schema(&self) -> &TableSchema {
        self.inner.table_schema()
    }

    fn filter(&self) -> Option<Arc<dyn PhysicalExpr>> {
        self.inner.filter()
    }

    fn exact_filter(&self) -> Option<Arc<dyn PhysicalExpr>> {
        self.inner.exact_filter()
    }

    fn with_batch_size(&self, batch_size: usize) -> Arc<dyn FileSource> {
        Self::rewrap(self.inner.with_batch_size(batch_size))
    }

    fn with_memory_pool(
        &self,
        memory_pool: &Arc<dyn MemoryPool>,
    ) -> Option<Arc<dyn FileSource>> {
        self.inner.with_memory_pool(memory_pool).map(Self::rewrap)
    }

    fn try_pushdown_projection(
        &self,
        projection: &ProjectionExprs,
    ) -> Result<Option<Arc<dyn FileSource>>> {
        Ok(self
            .inner
            .try_pushdown_projection(projection)?
            .map(Self::rewrap))
    }

    fn projection(&self) -> Option<&ProjectionExprs> {
        self.inner.projection()
    }

    fn metrics(&self) -> &ExecutionPlanMetricsSet {
        self.inner.metrics()
    }

    fn file_type(&self) -> &str {
        "vendored_parquet"
    }

    fn fmt_extra(&self, t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        self.inner.fmt_extra(t, f)
    }

    fn try_pushdown_filters(
        &self,
        filters: Vec<Arc<dyn PhysicalExpr>>,
        config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn FileSource>>> {
        let mut result = self.inner.try_pushdown_filters(filters, config)?;
        result.updated_node = result.updated_node.map(Self::rewrap);
        Ok(result)
    }

    fn try_pushdown_sort(
        &self,
        order: &[PhysicalSortExpr],
        eq_properties: &EquivalenceProperties,
    ) -> Result<SortOrderPushdownResult<Arc<dyn FileSource>>> {
        Ok(self
            .inner
            .try_pushdown_sort(order, eq_properties)?
            .map(Self::rewrap))
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.inner.apply_expressions(f)
    }
}

/// Replaces the [`ParquetSource`] of every scan in a finished physical plan.
///
/// `ParquetFormat::create_physical_plan` accepts only a [`ParquetSource`], so
/// listing tables cannot be given another source before planning.
#[derive(Debug, Default)]
pub struct UseVendoredPlanner;

impl UseVendoredPlanner {
    pub fn rewrite(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|node| {
            let Some((config, source)) = node
                .downcast_ref::<DataSourceExec>()
                .and_then(|exec| exec.downcast_to_file_source::<ParquetSource>())
            else {
                return Ok(Transformed::no(node));
            };
            let config = FileScanConfigBuilder::from(config.clone())
                .with_source(Arc::new(VendoredParquetSource::new(source.clone())))
                .build();
            Ok(Transformed::yes(
                DataSourceExec::from_data_source(config) as Arc<dyn ExecutionPlan>
            ))
        })
        .map(|t| t.data)
    }
}
