//! Native logical-dataset CSV sink with staged publication.

use std::fs::File;
use std::path::PathBuf;

use crate::batch::io::{BatchRows, BatchSink, Dataset};

#[path = "file_sinks/legacy.rs"]
pub mod legacy;

pub use legacy::{LegacyCsvSink, LegacyLayout, Projection};

/// CSV projection of native schemas (not the legacy mapped-column bundle).
/// Existing destination files are never replaced. Publication across files is
/// not atomic: a finish failure may leave already published files in place.
pub struct NativeCsvSink {
    directory: PathBuf,
    datasets: Vec<Dataset>,
    replace: bool,
    writers: Vec<(Dataset, PathBuf, PathBuf, csv::Writer<File>)>,
}

impl NativeCsvSink {
    /// Configure explicitly subscribed native datasets.
    pub fn new(directory: PathBuf, datasets: Vec<Dataset>) -> Self {
        Self {
            directory,
            datasets,
            replace: false,
            writers: Vec::new(),
        }
    }
}

impl NativeCsvSink {
    /// Use legacy batch replacement publication instead of native create-new semantics.
    pub fn replacing(mut self) -> Self {
        self.replace = true;
        self
    }
}

impl BatchSink for NativeCsvSink {
    fn name(&self) -> &str {
        "native-csv"
    }
    fn subscriptions(&self) -> Vec<Dataset> {
        self.datasets.clone()
    }
    fn begin(&mut self, datasets: &[Dataset]) -> Result<(), String> {
        std::fs::create_dir_all(&self.directory).map_err(|e| e.to_string())?;
        for dataset in datasets {
            let (name, header): (&str, &[&str]) = match dataset {
                Dataset::Relationships => (
                    "relationships",
                    &[
                        "a_id",
                        "b_id",
                        "score",
                        "rank",
                        "relationship_type",
                        "reason",
                    ],
                ),
                Dataset::Unmatched => ("unmatched", &["side", "id", "best_id", "best_score"]),
                Dataset::CandidateEdges => ("candidate_edges", &["a_id", "b_id", "rank", "score"]),
                Dataset::FieldScores => (
                    "field_scores",
                    &[
                        "a_id", "b_id", "field_a", "field_b", "method", "score", "weight",
                    ],
                ),
            };
            let destination = self.directory.join(format!("{name}.csv"));
            if !self.replace && destination.exists() {
                return Err(format!("output already exists: {}", destination.display()));
            }
            let temporary = self.directory.join(format!("{name}.csv.tmp"));
            let file = File::options()
                .write(true)
                .create_new(true)
                .open(&temporary)
                .map_err(|e| e.to_string())?;
            self.writers.push((
                *dataset,
                temporary,
                destination,
                csv::Writer::from_writer(file),
            ));
            self.writers
                .last_mut()
                .expect("writer just inserted")
                .3
                .write_record(header)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
    fn write_batch(&mut self, rows: BatchRows<'_>) -> Result<(), String> {
        let writer = &mut self
            .writers
            .iter_mut()
            .find(|(d, ..)| *d == rows.dataset())
            .ok_or("unsubscribed dataset")?
            .3;
        let result = match rows {
            BatchRows::Relationships(rows) => rows.iter().try_for_each(|r| {
                writer.serialize((
                    &r.a_id,
                    &r.b_id,
                    r.score,
                    r.rank,
                    &r.relationship_type,
                    &r.reason,
                ))
            }),
            BatchRows::Unmatched(rows) => rows.iter().try_for_each(|r| {
                writer.serialize((
                    if r.side == crate::models::Side::A {
                        "A"
                    } else {
                        "B"
                    },
                    &r.id,
                    &r.best_id,
                    r.best_score,
                ))
            }),
            BatchRows::CandidateEdges(rows) => rows
                .iter()
                .try_for_each(|r| writer.serialize((&r.a_id, &r.b_id, r.rank, r.score))),
            BatchRows::FieldScores(rows) => rows.iter().try_for_each(|r| {
                writer.serialize((
                    &r.a_id, &r.b_id, &r.field_a, &r.field_b, &r.method, r.score, r.weight,
                ))
            }),
        };
        result.map_err(|e| e.to_string())
    }
    fn finish(&mut self) -> Result<(), String> {
        for (_, temporary, destination, writer) in &mut self.writers {
            writer.flush().map_err(|e| e.to_string())?;
            // Hard-link publication has create-new semantics, unlike rename.
            if self.replace {
                std::fs::rename(temporary, destination).map_err(|e| e.to_string())?;
            } else {
                std::fs::hard_link(&*temporary, destination).map_err(|e| e.to_string())?;
                std::fs::remove_file(temporary).map_err(|e| e.to_string())?;
            }
        }
        self.writers.clear();
        Ok(())
    }
    fn abort(&mut self) -> Result<(), String> {
        let mut error = None;
        for (_, temporary, _, writer) in self.writers.drain(..) {
            drop(writer);
            if let Err(e) = std::fs::remove_file(temporary)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                error = Some(e.to_string());
            }
        }
        error.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::io::{Dispatcher, RelationshipRow};

    #[test]
    fn publishes_headers_and_rows_and_rejects_overwrite() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let mut sink = NativeCsvSink::new(
            dir.path().into(),
            vec![Dataset::Relationships, Dataset::Unmatched],
        );
        let row = RelationshipRow {
            a_id: "a,1".into(),
            b_id: "b".into(),
            score: Some(0.987654321),
            rank: Some(2),
            relationship_type: "match".into(),
            reason: None,
        };
        Dispatcher::new(&mut [&mut sink], false)?
            .deliver(|d| d.write(BatchRows::Relationships(&[row])))?;
        let mut reader = csv::Reader::from_path(dir.path().join("relationships.csv"))?;
        let row = reader.records().next().ok_or("missing row")??;
        assert_eq!(&row[0], "a,1", "CSV escaping must round trip");
        assert_eq!(
            &row[2], "0.987654321",
            "native evidence precision must survive"
        );
        assert_eq!(
            csv::Reader::from_path(dir.path().join("unmatched.csv"))?
                .records()
                .count(),
            0,
            "empty subscription must publish schema"
        );
        assert!(
            Dispatcher::new(&mut [&mut sink], false)?
                .deliver(|_| Ok(()))
                .is_err(),
            "must not overwrite published output"
        );
        Ok(())
    }

    #[test]
    fn abort_removes_staging_files() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let mut sink = NativeCsvSink::new(dir.path().into(), vec![Dataset::Relationships]);
        let outcome = Dispatcher::new(&mut [&mut sink], false)?.deliver(|_| {
            Err(crate::batch::io::IoError::new(
                "test",
                crate::batch::io::IoStage::Write,
                "injected",
            ))
        });
        assert!(outcome.is_err(), "injected failure must propagate");
        assert_eq!(
            std::fs::read_dir(dir.path())?.count(),
            0,
            "abort must remove owned staging files"
        );
        Ok(())
    }
}

impl Drop for NativeCsvSink {
    fn drop(&mut self) {
        let _ = self.abort();
    }
}
