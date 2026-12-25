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

use std::sync::Arc;

use arrow::datatypes::TimeUnit;
use datafusion_common::Result;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::morsel::Morselizer;
use datafusion_datasource_parquet::DefaultParquetFileReaderFactory;
use datafusion_datasource_parquet::schema_coercion::dictionary_reads_enabled;
use datafusion_datasource_parquet::source::{ParquetMorselizerFactory, ParquetSource};
use datafusion_physical_expr_adapter::DefaultPhysicalExprAdapterFactory;
use object_store::ObjectStore;

use crate::opener::{ParquetMorselizer, build_virtual_columns_state};

/// Opens Parquet files with this crate's planner.
#[derive(Debug)]
pub struct VendoredPlanner;

impl ParquetMorselizerFactory for VendoredPlanner {
    fn create_morselizer(
        &self,
        source: &ParquetSource,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        partition: usize,
    ) -> Result<Box<dyn Morselizer>> {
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
}
