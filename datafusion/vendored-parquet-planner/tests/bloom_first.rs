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

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use datafusion::arrow::array::{Int32Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::parquet::file::metadata::ParquetMetaDataReader;
use datafusion::parquet::file::properties::{EnabledStatistics, WriterProperties};
use datafusion::physical_plan::collect;
use datafusion::physical_plan::displayable;
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use futures::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload,
    ObjectMeta, ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload,
    PutResult,
};
use parking_lot::Mutex;
use vendored_parquet_planner::UseVendoredPlanner;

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
    vendored: bool,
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
    let ctx = SessionContext::new_with_config_rt(config, runtime);
    let url = url::Url::parse("test://bucket").unwrap();
    ctx.register_object_store(&url, Arc::clone(&store) as _);
    ctx.register_parquet("t", "test://bucket/t.parquet", ParquetReadOptions::new())
        .await
        .unwrap();

    let mut plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    if vendored {
        plan = UseVendoredPlanner::rewrite(plan).unwrap();
    }
    let text = displayable(plan.as_ref()).indent(false).to_string();
    assert_eq!(
        text.contains("file_type=vendored_parquet"),
        vendored,
        "{text}"
    );

    store.reads.lock().clear();
    let batches = collect(plan, ctx.task_ctx()).await.unwrap();
    let rows = pretty_format_batches(&batches).unwrap().to_string();
    let reads = store.reads.lock().clone();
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
            let (expected, _) = run(sql, pushdown, cache, false).await;
            let (actual, _) = run(sql, pushdown, cache, true).await;
            assert_eq!(
                expected, actual,
                "{sql}, pushdown_filters={pushdown}, metadata_cache={cache}"
            );
        }
    }
}

fn position(reads: &[Read], kind: Read) -> Option<usize> {
    reads.iter().position(|r| *r == kind)
}

#[tokio::test]
async fn bloom_filters_are_read_before_the_page_index() {
    let sql = "SELECT s FROM t WHERE a = 51";
    let (_, stock) = run(sql, false, false, false).await;
    let (_, vendored) = run(sql, false, false, true).await;
    println!("stock:    {stock:?}\nvendored: {vendored:?}");
    assert!(
        position(&stock, Read::PageIndex).unwrap()
            < position(&stock, Read::Bloom).unwrap()
    );
    assert!(
        position(&vendored, Read::Bloom).unwrap()
            < position(&vendored, Read::PageIndex).unwrap()
    );
}

#[tokio::test]
async fn no_page_index_read_when_bloom_filters_prune_everything() {
    let sql = "SELECT s FROM t WHERE a = 50";
    let (_, stock) = run(sql, false, false, false).await;
    let (_, vendored) = run(sql, false, false, true).await;
    println!("stock:    {stock:?}\nvendored: {vendored:?}");
    assert!(stock.contains(&Read::PageIndex));
    assert!(vendored.contains(&Read::Bloom));
    assert!(!vendored.contains(&Read::PageIndex));
}

/// Planning a listing table caches the footer together with the page index, so
/// the scan has no page index read to move or avoid.
#[tokio::test]
async fn metadata_cache_leaves_no_page_index_read_to_reorder() {
    let sql = "SELECT s FROM t WHERE a = 51";
    for vendored in [false, true] {
        let (_, reads) = run(sql, false, true, vendored).await;
        assert!(reads.contains(&Read::Bloom));
        assert!(!reads.contains(&Read::PageIndex));
    }
}
