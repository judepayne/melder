//! Bounded file input adapter, sharing the compatibility streaming parsers.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::thread::JoinHandle;

use crate::batch::io::{BatchSource, SourcePolicy};
use crate::error::DataError;
use crate::models::Record;

type FileChunk = Result<Vec<(String, Record)>, DataError>;

/// One-pass file source. Dropping or closing cancels the reader at its next chunk.
/// Format-specific empty-ID and schema policy is retained by the parser.
/// Duplicates are delivered in order; the destination owns duplicate handling.
pub struct FileBatchSource {
    path: PathBuf,
    id_field: String,
    required_fields: Vec<String>,
    format: Option<String>,
    receiver: Option<Receiver<FileChunk>>,
    worker: Option<JoinHandle<()>>,
    pending: Option<Vec<(String, Record)>>,
    opened: bool,
}

impl FileBatchSource {
    /// Bind a file without opening it. Records are delivered in file order.
    pub fn new(
        path: &Path,
        id_field: &str,
        required_fields: &[String],
        format: Option<&str>,
    ) -> Self {
        Self {
            path: path.into(),
            id_field: id_field.into(),
            required_fields: required_fields.into(),
            format: format.map(str::to_owned),
            receiver: None,
            worker: None,
            pending: None,
            opened: false,
        }
    }

    fn start(&mut self, chunk_size: usize) -> Result<(), DataError> {
        if self.opened {
            return Err(DataError::Parse("file source already opened".into()));
        }
        self.opened = true;
        let path = self.path.clone();
        let id = self.id_field.clone();
        let fields = self.required_fields.clone();
        let format = self.format.clone();
        let (sender, receiver) = mpsc::sync_channel(0);
        self.receiver = Some(receiver);
        self.worker = Some(std::thread::spawn(move || {
            let result = super::parse_dataset(
                &path,
                &id,
                &fields,
                format.as_deref(),
                chunk_size.max(1),
                &mut |rows| {
                    sender
                        .send(Ok(rows))
                        .map_err(|_| DataError::Parse("file source cancelled".into()))
                },
            );
            if let Err(error) = result {
                let _ = sender.send(Err(error));
            }
        }));
        Ok(())
    }

    fn pull(&mut self) -> Result<Option<Vec<(String, Record)>>, DataError> {
        if let Some(rows) = self.pending.take() {
            return Ok(Some(rows));
        }
        let receiver = self
            .receiver
            .as_ref()
            .ok_or_else(|| DataError::Parse("file source is not open".into()))?;
        match receiver.recv() {
            Ok(rows) => rows.map(Some),
            Err(_) => Ok(None),
        }
    }

    pub(super) fn stream(
        &mut self,
        chunk_size: usize,
        callback: &mut dyn FnMut(Vec<(String, Record)>) -> Result<(), DataError>,
    ) -> Result<usize, DataError> {
        self.start(chunk_size)?;
        let result = (|| {
            let mut total = 0;
            while let Some(rows) = self.pull()? {
                total += rows.len();
                callback(rows)?;
            }
            Ok(total)
        })();
        let close = self.close().map_err(DataError::Parse);
        match result {
            Err(error) => Err(error),
            Ok(total) => close.map(|_| total),
        }
    }
}

impl BatchSource for FileBatchSource {
    fn name(&self) -> &str {
        "file"
    }

    fn open(&mut self) -> Result<Vec<String>, String> {
        self.start(256).map_err(|e| e.to_string())?;
        self.pending = self.pull().map_err(|e| e.to_string())?;
        let mut schema = Vec::new();
        let format = self.format.clone().unwrap_or_else(|| {
            self.path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("csv")
                .to_owned()
        });
        if format.eq_ignore_ascii_case("csv") {
            let mut reader = ::csv::ReaderBuilder::new()
                .trim(::csv::Trim::Headers)
                .from_path(&self.path)
                .map_err(|e| e.to_string())?;
            schema.extend(
                reader
                    .headers()
                    .map_err(|e| e.to_string())?
                    .iter()
                    .map(str::to_owned),
            );
        }
        #[cfg(feature = "parquet-format")]
        if format.eq_ignore_ascii_case("parquet") {
            let file = std::fs::File::open(&self.path).map_err(|e| e.to_string())?;
            let builder =
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                    .map_err(|e| e.to_string())?;
            schema.extend(builder.schema().fields().iter().map(|f| f.name().clone()));
        }
        if schema.is_empty() {
            schema.push(self.id_field.clone());
        }
        if let Some(rows) = &self.pending {
            for (_, row) in rows {
                schema.extend(row.keys().cloned());
            }
        }
        schema.sort();
        schema.dedup();
        Ok(schema)
    }

    fn next_batch(&mut self) -> Result<Option<Vec<Record>>, String> {
        self.pull()
            .map(|rows| rows.map(|rows| rows.into_iter().map(|(_, row)| row).collect()))
            .map_err(|e| e.to_string())
    }

    fn policy(&self) -> SourcePolicy {
        SourcePolicy::File
    }

    fn close(&mut self) -> Result<(), String> {
        self.pending = None;
        self.receiver = None;
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| "file reader panicked".to_owned())?;
        }
        Ok(())
    }
}

impl Drop for FileBatchSource {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_policy_preserves_large_sparse_jsonl_and_raw_ids()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("rows.jsonl");
        let large = "x".repeat(16 * 1024 * 1024 + 1);
        std::fs::write(
            &path,
            format!(
                "{{\"id\":\" 001 \",\"value\":\"{large}\"}}\n{{\"id\":\"002\",\"other\":null}}\n"
            ),
        )?;
        let (records, ids) = super::super::load_dataset(&path, "id", &[], None)?;
        assert_eq!(ids, vec!["001", "002"], "keys are trimmed");
        assert_eq!(records["001"]["id"], " 001 ", "raw field preserved");
        let mut source = FileBatchSource::new(&path, "id", &[], None);
        let mut seen = Vec::new();
        crate::batch::io::ingest_source(
            &mut source,
            crate::models::Side::A,
            "id",
            |id, record| {
                seen.push((id, record));
                Ok(())
            },
        )?;
        assert_eq!(seen.len(), 2, "large and sparse rows remain valid");
        for (id, record) in seen {
            assert_eq!(record, records[&id], "adapter matches memory loader");
        }
        Ok(())
    }

    #[test]
    fn file_duplicate_policy_and_empty_csv_id() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("rows.csv");
        std::fs::write(&path, "id,value\n,a\n,b\n")?;
        assert!(
            matches!(
                super::super::load_dataset(&path, "id", &[], None),
                Err(DataError::DuplicateId { .. })
            ),
            "memory rejects duplicates"
        );
        let mut source = FileBatchSource::new(&path, "id", &[], None);
        let mut seen = Vec::new();
        crate::batch::io::ingest_source(&mut source, crate::models::Side::A, "id", |id, _| {
            seen.push(id);
            Ok(())
        })?;
        assert_eq!(seen, vec!["", ""], "streaming store owns duplicate policy");
        Ok(())
    }

    #[test]
    fn fallible_consumer_stops_before_invalid_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("rows.jsonl");
        std::fs::write(&path, "{\"id\":\"001\"}\ninvalid\n").expect("fixture");
        let error = super::super::try_stream_dataset(&path, "id", &[], None, 1, &mut |_| {
            Err(crate::error::DataError::Parse("consumer stopped".into()))
        })
        .expect_err("consumer must fail");
        assert!(
            error.to_string().contains("consumer stopped"),
            "must not parse next row"
        );
    }

    #[test]
    fn close_cancels_reader_and_csv_preserves_schema() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("rows.csv");
        std::fs::write(&path, "id,value\n001,a\n001,b\n").expect("fixture");
        let mut source = FileBatchSource::new(&path, "id", &[], None);
        assert_eq!(
            source.open().expect("open"),
            vec!["id", "value"],
            "named schema"
        );
        assert_eq!(
            source.next_batch().expect("read").expect("row")[0]["id"],
            "001",
            "string ID"
        );
        source.close().expect("cancel without draining");
    }
}
