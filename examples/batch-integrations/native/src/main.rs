//! External native API smoke test and file-baseline parity gate (no CLI or Arrow).

use std::collections::BTreeSet;
use std::error::Error;
use std::path::{Path, PathBuf};

use melder::batch::io::{BatchRows, BatchSink, BatchSource, Dataset};
use melder::batch::native::run_batch_with_io;
use melder::config::{BatchJob, Config};
use melder::models::{Record, Side};

// The CSV fixture adapter is deliberately local to this consumer. It opens once,
// yields bounded batches, and never needs a row count or a second scan.
struct Source {
    path: PathBuf,
    reader: Option<csv::Reader<std::fs::File>>,
    headers: Vec<String>,
    opens: usize,
    closes: usize,
}
impl Source {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            reader: None,
            headers: Vec::new(),
            opens: 0,
            closes: 0,
        }
    }
}
impl BatchSource for Source {
    fn name(&self) -> &str {
        "fixture"
    }
    fn open(&mut self) -> Result<Vec<String>, String> {
        self.opens += 1;
        if self.opens != 1 {
            return Err("source reopened".into());
        }
        let mut reader = csv::Reader::from_path(&self.path).map_err(|e| e.to_string())?;
        self.headers = reader
            .headers()
            .map_err(|e| e.to_string())?
            .iter()
            .map(str::to_owned)
            .collect();
        self.reader = Some(reader);
        Ok(self.headers.clone())
    }
    fn next_batch(&mut self) -> Result<Option<Vec<Record>>, String> {
        let reader = self.reader.as_mut().ok_or("source not open")?;
        let mut rows = Vec::new();
        for row in reader.records().take(2) {
            let row = row.map_err(|e| e.to_string())?;
            rows.push(
                self.headers
                    .iter()
                    .cloned()
                    .zip(row.iter().map(str::to_owned))
                    .collect(),
            );
        }
        Ok((!rows.is_empty()).then_some(rows))
    }
    fn close(&mut self) -> Result<(), String> {
        self.closes += 1;
        self.reader = None;
        Ok(())
    }
}

#[derive(Default)]
struct Collector {
    requested: Vec<Dataset>,
    relationships: BTreeSet<Vec<String>>,
    unmatched: BTreeSet<Vec<String>>,
    begun: usize,
    finished: usize,
    aborted: usize,
    writes: Vec<Dataset>,
}
impl BatchSink for Collector {
    fn name(&self) -> &str {
        "collector"
    }
    fn subscriptions(&self) -> Vec<Dataset> {
        self.requested.clone()
    }
    fn begin(&mut self, datasets: &[Dataset]) -> Result<(), String> {
        if datasets != self.requested {
            return Err("subscription changed".into());
        }
        self.begun += 1;
        Ok(())
    }
    fn write_batch(&mut self, rows: BatchRows<'_>) -> Result<(), String> {
        if !self.requested.contains(&rows.dataset()) {
            return Err("unrequested delivery".into());
        }
        self.writes.push(rows.dataset());
        match rows {
            BatchRows::Relationships(rows) => {
                for row in rows {
                    self.relationships.insert(vec![
                        row.b_id.clone(),
                        row.a_id.clone(),
                        row.score.map(|s| format!("{s:.4}")).unwrap_or_default(),
                        row.relationship_type.clone(),
                        row.reason.clone().unwrap_or_default(),
                        row.rank.map(|r| r.to_string()).unwrap_or_default(),
                    ]);
                }
            }
            BatchRows::Unmatched(rows) => {
                for row in rows {
                    if row.side != Side::B {
                        return Err("unexpected unmatched side".into());
                    }
                    self.unmatched.insert(vec![
                        row.id.clone(),
                        row.best_score
                            .map(|s| format!("{s:.4}"))
                            .unwrap_or_default(),
                        row.best_id.clone().unwrap_or_default(),
                    ]);
                }
            }
            _ => return Err("unexpected evidence".into()),
        }
        Ok(())
    }
    fn finish(&mut self) -> Result<(), String> {
        self.finished += 1;
        Ok(())
    }
    fn abort(&mut self) -> Result<(), String> {
        self.aborted += 1;
        Ok(())
    }
}

fn golden(path: &Path, columns: &[&str]) -> Result<BTreeSet<Vec<String>>, Box<dyn Error>> {
    let mut reader = csv::Reader::from_path(path)?;
    let headers = reader.headers()?.clone();
    let indices = columns
        .iter()
        .map(|name| {
            headers
                .iter()
                .position(|h| h == *name)
                .ok_or_else(|| format!("missing golden column {name}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    reader
        .records()
        .map(|row| {
            let row = row?;
            Ok(indices.iter().map(|&i| row[i].to_owned()).collect())
        })
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    // Anchor to the manifest, not the invoking working directory.
    let baseline =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../benchmarks/batch/io_connectors");
    for strategy in ["graph", "greedy"] {
        let text =
            std::fs::read_to_string(baseline.join(format!("fixtures/{strategy}.yaml.template")))?;
        let mut config: Config = serde_yaml::from_str(&text)?;
        // The baseline captured evidence; this initial API intentionally cannot.
        config.scoring_log.enabled = false;
        let job = BatchJob::new(config)?;
        let expected_relationships = golden(
            &baseline.join(format!("golden/{strategy}/relationships.csv")),
            &[
                "b_id",
                "a_id",
                "score",
                "relationship_type",
                "reason",
                "rank",
            ],
        )?;
        let expected_unmatched = golden(
            &baseline.join(format!("golden/{strategy}/unmatched.csv")),
            &["b_id", "best_score", "best_a_id"],
        )?;
        for requested in [
            vec![Dataset::Relationships],
            vec![Dataset::Unmatched],
            vec![Dataset::Relationships, Dataset::Unmatched],
        ] {
            let mut a = Source::new(baseline.join("fixtures/a.csv"));
            let mut b = Source::new(baseline.join("fixtures/b.csv"));
            let mut sink = Collector {
                requested: requested.clone(),
                ..Collector::default()
            };
            run_batch_with_io(&job, &mut a, &mut b, &mut [&mut sink])?;
            assert_eq!(
                (a.opens, a.closes, b.opens, b.closes),
                (1, 1, 1, 1),
                "one-pass lifecycle"
            );
            assert_eq!(
                (sink.begun, sink.finished, sink.aborted),
                (1, 1, 0),
                "successful sink lifecycle"
            );
            assert_eq!(
                sink.relationships,
                if requested.contains(&Dataset::Relationships) {
                    expected_relationships.clone()
                } else {
                    BTreeSet::new()
                },
                "{strategy}: relationship parity"
            );
            assert_eq!(
                sink.unmatched,
                if requested.contains(&Dataset::Unmatched) {
                    expected_unmatched.clone()
                } else {
                    BTreeSet::new()
                },
                "{strategy}: unmatched parity"
            );
            assert!(
                sink.writes.iter().all(|d| requested.contains(d)),
                "unsubscribed delivery"
            );
            println!("PASS {strategy} {requested:?}");
        }
    }
    Ok(())
}
