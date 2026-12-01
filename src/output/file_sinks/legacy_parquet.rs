//! Bounded legacy Parquet sink using the same projection as CSV.

use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, StringArray, UInt8Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;

use crate::batch::io::{BatchRows, BatchSink, Dataset};
use crate::output::native_csv::legacy::{Cell, LegacyLayout, Projection, stem};

/// Legacy typed Parquet bundle, staged until successful finish.
pub struct LegacyParquetSink<P: Projection> {
    layout: LegacyLayout,
    projection: P,
    writers: Vec<(Dataset, PathBuf, PathBuf, Option<ArrowWriter<File>>)>,
}
impl<P: Projection> LegacyParquetSink<P> {
    /// Bind a mapped schema and bounded auxiliary record lookup.
    pub fn new(layout: LegacyLayout, projection: P) -> Self {
        Self {
            layout,
            projection,
            writers: Vec::new(),
        }
    }
    fn schema(&self, d: Dataset) -> Arc<Schema> {
        let names = self.layout.columns(d);
        let len = names.len();
        Arc::new(Schema::new(
            names
                .into_iter()
                .enumerate()
                .map(|(i, name)| {
                    let (ty, nullable) = match d {
                        Dataset::Relationships => match i {
                            0 | 1 | 3 => (DataType::Utf8, false),
                            2 => (DataType::Float64, true),
                            5 => (DataType::UInt8, true),
                            _ => (DataType::Utf8, true),
                        },
                        Dataset::Unmatched => {
                            if i == len - 2 {
                                (DataType::Float64, true)
                            } else {
                                (DataType::Utf8, i != 0)
                            }
                        }
                        Dataset::CandidateEdges => (
                            match i {
                                1 => DataType::UInt8,
                                3 => DataType::Float64,
                                _ => DataType::Utf8,
                            },
                            false,
                        ),
                        Dataset::FieldScores => (
                            if i >= 5 {
                                DataType::Float64
                            } else {
                                DataType::Utf8
                            },
                            false,
                        ),
                    };
                    Field::new(name, ty, nullable)
                })
                .collect::<Vec<_>>(),
        ))
    }
}
impl<P: Projection> BatchSink for LegacyParquetSink<P> {
    fn name(&self) -> &str {
        "legacy-parquet"
    }
    fn subscriptions(&self) -> Vec<Dataset> {
        // Full field evidence is owned by EvidenceParquetSink; this sink
        // supplies only the legacy mapped tables (including rank > 1).
        self.layout
            .datasets()
            .into_iter()
            .filter(|d| *d != Dataset::FieldScores)
            .collect()
    }
    fn begin(&mut self, datasets: &[Dataset]) -> Result<(), String> {
        std::fs::create_dir_all(&self.layout.directory).map_err(|e| e.to_string())?;
        for &d in datasets {
            let dest = self.layout.directory.join(format!("{}.parquet", stem(d)));
            let tmp = dest.with_extension("parquet.tmp");
            let file = File::options()
                .write(true)
                .create_new(true)
                .open(&tmp)
                .map_err(|e| e.to_string())?;
            self.writers.push((d, tmp, dest, None));
            let writer =
                ArrowWriter::try_new(file, self.schema(d), None).map_err(|e| e.to_string())?;
            self.writers.last_mut().expect("inserted writer").3 = Some(writer);
        }
        Ok(())
    }
    fn write_batch(&mut self, rows: BatchRows<'_>) -> Result<(), String> {
        let d = rows.dataset();
        let schema = self.schema(d);
        let writer = self
            .writers
            .iter_mut()
            .find(|w| w.0 == d)
            .and_then(|w| w.3.as_mut())
            .ok_or("dataset not begun")?;
        // Flush at a fixed row bound, even if a native caller supplies a huge batch.
        let mut buffer = Vec::new();
        let flush = |buffer: &mut Vec<Vec<Cell>>,
                     writer: &mut ArrowWriter<File>|
         -> Result<(), String> {
            if buffer.is_empty() {
                return Ok(());
            }
            let columns: Vec<ArrayRef> = schema
                .fields()
                .iter()
                .enumerate()
                .map(|(i, f)| match f.data_type() {
                    DataType::Float64 => Arc::new(Float64Array::from(
                        buffer
                            .iter()
                            .map(|r| match r[i] {
                                Cell::Float(n) => Some(n),
                                _ => None,
                            })
                            .collect::<Vec<_>>(),
                    )) as ArrayRef,
                    DataType::UInt8 => Arc::new(UInt8Array::from(
                        buffer
                            .iter()
                            .map(|r| match r[i] {
                                Cell::Rank(n) => Some(n),
                                _ => None,
                            })
                            .collect::<Vec<_>>(),
                    )),
                    _ => Arc::new(StringArray::from(
                        buffer
                            .iter()
                            .map(|r| match &r[i] {
                                Cell::Text(s) => Some(s.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>(),
                    )),
                })
                .collect();
            let batch = RecordBatch::try_new(schema.clone(), columns).map_err(|e| e.to_string())?;
            writer.write(&batch).map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())?;
            buffer.clear();
            Ok(())
        };
        self.layout.project(rows, &mut self.projection, |row| {
            buffer.push(row);
            if buffer.len() == 1024 {
                flush(&mut buffer, writer)?;
            }
            Ok(())
        })?;
        flush(&mut buffer, writer)
    }
    fn finish(&mut self) -> Result<(), String> {
        for (_, tmp, dest, writer) in &mut self.writers {
            if let Some(w) = writer.take() {
                w.close().map_err(|e| e.to_string())?;
            }
            std::fs::rename(&*tmp, dest).map_err(|e| e.to_string())?;
        }
        self.writers.clear();
        Ok(())
    }
    fn abort(&mut self) -> Result<(), String> {
        let mut error = None;
        for (_, tmp, _, writer) in self.writers.drain(..) {
            drop(writer);
            if let Err(e) = std::fs::remove_file(tmp)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                error = Some(e.to_string());
            }
        }
        error.map_or(Ok(()), Err)
    }
}
impl<P: Projection> Drop for LegacyParquetSink<P> {
    fn drop(&mut self) {
        let _ = self.abort();
    }
}
