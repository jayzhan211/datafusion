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

//! Runs the same SQL with DataFusion's planner and the vendored one, and
//! compares the rows and the order of the object store reads.

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion::arrow::array::{Int32Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::catalog::Session;
use datafusion::common::{GetExt, Result};
use datafusion::datasource::file_format::parquet::{ParquetFormat, ParquetFormatFactory};
use datafusion::datasource::file_format::{FileFormat, FileFormatFactory};
use datafusion::datasource::listing::ListingOptions;
use datafusion::datasource::physical_plan::{FileScanConfig, FileSource, ParquetSource};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::parquet::file::metadata::ParquetMetaDataReader;
use datafusion::parquet::file::properties::{EnabledStatistics, WriterProperties};
use datafusion::physical_plan::collect;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_datasource::morsel::Morselizer;
use datafusion_datasource_parquet::source::ParquetMorselizerFactory;
use futures::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload,
    ObjectMeta, ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload,
    PutResult,
};
use parking_lot::Mutex;
use vendored_parquet_planner::VendoredPlanner;

/// How the table `t` gets its planner.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Setup {
    /// DataFusion's planner
    Stock,
    /// The vendored planner, set on the `ParquetFormat` of a listing table
    ListingOptions,
    /// The vendored planner, set by the format factory behind `STORED AS PARQUET`
    CreateExternalTable,
    /// A factory that forwards to DataFusion's planner
    Forwarding,
}

const VENDORED: [Setup; 2] = [Setup::ListingOptions, Setup::CreateExternalTable];

#[derive(Debug)]
struct VendoredFormatFactory(ParquetFormatFactory);

impl GetExt for VendoredFormatFactory {
    fn get_ext(&self) -> String {
        self.0.get_ext()
    }
}

impl FileFormatFactory for VendoredFormatFactory {
    fn create(
        &self,
        state: &dyn Session,
        format_options: &HashMap<String, String>,
    ) -> Result<Arc<dyn FileFormat>> {
        let format = self.0.create(state, format_options)?;
        let options = format
            .downcast_ref::<ParquetFormat>()
            .expect("made by ParquetFormatFactory")
            .options()
            .clone();
        Ok(Arc::new(
            ParquetFormat::new()
                .with_options(options)
                .with_morselizer_factory(Arc::new(VendoredPlanner)),
        ))
    }

    fn default(&self) -> Arc<dyn FileFormat> {
        Arc::new(ParquetFormat::new().with_morselizer_factory(Arc::new(VendoredPlanner)))
    }
}

#[derive(Debug, Default)]
struct ForwardingFactory {
    calls: AtomicUsize,
}

impl ParquetMorselizerFactory for ForwardingFactory {
    fn create_morselizer(
        &self,
        source: &ParquetSource,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        partition: usize,
    ) -> Result<Box<dyn Morselizer>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        source.create_morselizer(object_store, base_config, partition)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Read {
    Bloom,
    PageIndex,
    Other,
}

#[derive(Debug)]
struct RecordingStore {
    inner: InMemory,
    file_size: u64,
    bloom: Vec<Range<u64>>,
    page_index: Vec<Range<u64>>,
    reads: Mutex<Vec<Read>>,
}

impl RecordingStore {
    fn record(&self, range: &Range<u64>) {
        let hits = |known: &[Range<u64>]| {
            known
                .iter()
                .any(|k| range.start < k.end && k.start < range.end)
        };
        let kind = if hits(&self.bloom) {
            Read::Bloom
        } else if hits(&self.page_index) {
            Read::PageIndex
        } else {
            Read::Other
        };
        self.reads.lock().push(kind);
    }
}

impl fmt::Display for RecordingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RecordingStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for RecordingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        if !options.head {
            self.record(&match &options.range {
                Some(GetRange::Bounded(r)) => r.clone(),
                Some(GetRange::Offset(start)) => *start..self.file_size,
                Some(GetRange::Suffix(n)) => {
                    self.file_size.saturating_sub(*n)..self.file_size
                }
                None => 0..self.file_size,
            });
        }
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<bytes::Bytes>> {
        ranges.iter().for_each(|r| self.record(r));
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&Path>,
    ) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// Row group 0 holds the even numbers in 0..=100 except 50, row group 1 the
/// odd ones, so statistics cannot rule out `a = 50` but Bloom filters can.
fn file_bytes() -> bytes::Bytes {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("s", DataType::Utf8, true),
    ]));
    let evens: Vec<i32> = (0..=100).step_by(2).filter(|v| *v != 50).collect();
    let odds: Vec<i32> = (1..100).step_by(2).collect();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(50))
        .set_data_page_row_count_limit(10)
        .set_write_batch_size(10)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_bloom_filter_enabled(true)
        .build();
    let mut out = vec![];
    let mut writer =
        ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(props)).unwrap();
    for values in [evens, odds] {
        let strings = values.iter().map(|v| format!("s{v}")).collect::<Vec<_>>();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(values)),
                Arc::new(StringArray::from(strings)),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    out.into()
}

/// Rows and reads of `sql`, not counting reads made before execution.
async fn run(
    sql: &str,
    pushdown: bool,
    metadata_cache: bool,
    setup: Setup,
) -> (String, Vec<Read>) {
    let bytes = file_bytes();
    let metadata = ParquetMetaDataReader::new()
        .parse_and_finish(&bytes)
        .unwrap();
    assert_eq!(metadata.num_row_groups(), 2);
    let columns = || metadata.row_groups().iter().flat_map(|rg| rg.columns());
    let bloom = columns()
        .map(|c| {
            let start = c.bloom_filter_offset().unwrap() as u64;
            start..start + c.bloom_filter_length().unwrap() as u64
        })
        .collect();
    let page_index = columns()
        .flat_map(|c| [c.column_index_range(), c.offset_index_range()])
        .map(Option::unwrap)
        .collect();
    let store = Arc::new(RecordingStore {
        inner: InMemory::new(),
        file_size: bytes.len() as u64,
        bloom,
        page_index,
        reads: Mutex::default(),
    });
    store
        .put(&Path::from("t.parquet"), bytes.into())
        .await
        .unwrap();

    let mut runtime = RuntimeEnvBuilder::new();
    if !metadata_cache {
        runtime = runtime.with_metadata_cache_limit(0);
    }
    let runtime = runtime.build_arc().unwrap();
    // A small size hint keeps the page index out of the footer read.
    let config = SessionConfig::new()
        .with_target_partitions(1)
        .set_usize("datafusion.execution.parquet.metadata_size_hint", 8)
        .set_bool("datafusion.execution.parquet.pushdown_filters", pushdown);
    let mut state = SessionStateBuilder::new()
        .with_config(config)
        .with_runtime_env(runtime)
        .with_default_features()
        .build();
    if setup == Setup::CreateExternalTable {
        state
            .register_file_format(
                Arc::new(VendoredFormatFactory(ParquetFormatFactory::new())),
                true,
            )
            .unwrap();
    }
    let ctx = SessionContext::new_with_state(state);
    let url = url::Url::parse("test://bucket").unwrap();
    ctx.register_object_store(&url, Arc::clone(&store) as _);

    let forwarding = Arc::new(ForwardingFactory::default());
    if setup == Setup::CreateExternalTable {
        ctx.sql(
            "CREATE EXTERNAL TABLE t STORED AS PARQUET LOCATION 'test://bucket/t.parquet'",
        )
        .await
        .unwrap();
    } else {
        let mut format = ParquetFormat::new()
            .with_options(ctx.state().default_table_options().parquet);
        match setup {
            Setup::ListingOptions => {
                format = format.with_morselizer_factory(Arc::new(VendoredPlanner));
            }
            Setup::Forwarding => {
                format = format.with_morselizer_factory(Arc::clone(&forwarding) as _);
            }
            Setup::Stock | Setup::CreateExternalTable => {}
        }
        let options = ListingOptions::new(Arc::new(format));
        ctx.register_listing_table("t", "test://bucket/t.parquet", options, None, None)
            .await
            .unwrap();
    }

    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();

    store.reads.lock().clear();
    let batches = collect(plan, ctx.task_ctx()).await.unwrap();
    let rows = pretty_format_batches(&batches).unwrap().to_string();
    let reads = store.reads.lock().clone();
    assert_eq!(
        forwarding.calls.load(Ordering::Relaxed) > 0,
        setup == Setup::Forwarding
    );
    (rows, reads)
}

#[tokio::test]
async fn same_rows_as_datafusion() {
    for sql in [
        "SELECT * FROM t",
        "SELECT s FROM t WHERE a = 50",
        "SELECT s FROM t WHERE a = 51",
        "SELECT a, s FROM t WHERE a > 90",
        "SELECT a + 1 AS b FROM t WHERE s = 's7' OR a < 3",
        "SELECT a FROM t ORDER BY a DESC LIMIT 5",
        "SELECT count(*), sum(a) FROM t WHERE a % 3 = 0",
        "SELECT a FROM t LIMIT 3",
    ] {
        for (pushdown, cache) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let (expected, stock) = run(sql, pushdown, cache, Setup::Stock).await;
            for setup in VENDORED {
                let (actual, _) = run(sql, pushdown, cache, setup).await;
                assert_eq!(
                    expected, actual,
                    "{sql}, pushdown_filters={pushdown}, metadata_cache={cache}, {setup:?}"
                );
            }
            let forwarded = run(sql, pushdown, cache, Setup::Forwarding).await;
            assert_eq!((expected, stock), forwarded, "{sql}");
        }
    }
}

fn position(reads: &[Read], kind: Read) -> Option<usize> {
    reads.iter().position(|r| *r == kind)
}

#[tokio::test]
async fn bloom_filters_are_read_before_the_page_index() {
    let sql = "SELECT s FROM t WHERE a = 51";
    let (_, stock) = run(sql, false, false, Setup::Stock).await;
    assert!(
        position(&stock, Read::PageIndex).unwrap()
            < position(&stock, Read::Bloom).unwrap()
    );
    for setup in VENDORED {
        let (_, reads) = run(sql, false, false, setup).await;
        println!("stock: {stock:?}\n{setup:?}: {reads:?}");
        assert!(
            position(&reads, Read::Bloom).unwrap()
                < position(&reads, Read::PageIndex).unwrap()
        );
    }
}

#[tokio::test]
async fn no_page_index_read_when_bloom_filters_prune_everything() {
    let sql = "SELECT s FROM t WHERE a = 50";
    let (_, stock) = run(sql, false, false, Setup::Stock).await;
    assert!(stock.contains(&Read::PageIndex));
    for setup in VENDORED {
        let (_, reads) = run(sql, false, false, setup).await;
        println!("stock: {stock:?}\n{setup:?}: {reads:?}");
        assert!(reads.contains(&Read::Bloom));
        assert!(!reads.contains(&Read::PageIndex));
    }
}

/// Planning a listing table caches the footer together with the page index, so
/// the scan has no page index read to move or avoid.
#[tokio::test]
async fn metadata_cache_leaves_no_page_index_read_to_reorder() {
    let sql = "SELECT s FROM t WHERE a = 51";
    for setup in [Setup::Stock, Setup::ListingOptions] {
        let (_, reads) = run(sql, false, true, setup).await;
        assert!(reads.contains(&Read::Bloom));
        assert!(!reads.contains(&Read::PageIndex));
    }
}
