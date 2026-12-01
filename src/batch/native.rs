//! Native one-pass batch runner. No CLI, file sources or output paths required.
//!
//! Phase 1 owns an ephemeral memory store and CrossMap. Assignment completes
//! before sinks begin; delivery failure does not roll back completed matching.
//! Retries are fresh jobs. There is no durable WAL or cross-sink transaction.

use thiserror::Error;

use crate::config::BatchJob;
use crate::crossmap::MemoryCrossMap;
use crate::error::MelderError;
use crate::matching::exclusions::Exclusions;
use crate::models::Side;
use crate::store::{RecordStore, memory::MemoryStore};

use super::io::{BatchSink, BatchSource, Dispatcher, IoError, ingest_source};
use super::{BatchStats, run_batch};

/// Failure in ingestion/delivery or the shared matching engine.
#[derive(Debug, Error)]
pub enum BatchError {
    #[error(transparent)]
    Io(#[from] IoError),
    #[error(transparent)]
    Matching(#[from] MelderError),
}

/// Statistics for a completed native run and delivery.
pub struct BatchReport {
    pub stats: BatchStats,
}

/// Run an ephemeral memory job with synchronous, borrowed native connectors.
///
/// Supports relationships, unmatched delivery and explicitly configured embeddings.
/// Evidence, durable state and seeded links are outside this API slice. File inputs use
/// `crate::data::FileBatchSource`, the same adapter used by CLI file ingestion.
/// Sources are consumed A then B, once. Only requested output rows are produced.
pub fn run_batch_with_io<'a>(
    job: &BatchJob,
    a: &'a mut dyn BatchSource,
    b: &'a mut dyn BatchSource,
    sinks: &mut [&mut dyn BatchSink],
) -> Result<BatchReport, BatchError> {
    let mut dispatcher = Dispatcher::new(sinks, false)?;
    let config = job.config();
    let store = MemoryStore::new(&config.blocking);
    for (side, source, id_field) in [
        (Side::A, a, config.datasets.a.id_field.as_str()),
        (Side::B, b, config.datasets.b.id_field.as_str()),
    ] {
        ingest_source(source, side, id_field, |id, record| {
            if store.contains(side, &id).map_err(|e| e.to_string())? {
                return Err(format!("duplicate record ID: {id}"));
            }
            store
                .insert(side, &id, &record)
                .map_err(|e| e.to_string())?;
            store
                .blocking_insert(side, &id, &record)
                .map_err(|e| e.to_string())?;
            store.mark_unmatched(side, &id).map_err(|e| e.to_string())?;
            Ok(())
        })?;
    }
    let mut index_a = None;
    let mut index_b = None;
    if !crate::vectordb::embedding_field_specs(config).is_empty() {
        let encoder = crate::state::state::build_encoder(config, false)?;
        // Native sources have no trusted file identity. Always diff actual store
        // text, never fingerprint dataset paths or connector programs. Remote
        // model identity is not declared independently of the command, so keep
        // remote runs deliberately cold rather than reusing ambiguous vectors.
        let remote = config.embeddings.remote_encoder_cmd.is_some();
        for (side, slot, cache) in [
            (
                Side::A,
                &mut index_a,
                Some(config.embeddings.a_cache_dir.as_str()),
            ),
            (
                Side::B,
                &mut index_b,
                config.embeddings.b_cache_dir.as_deref(),
            ),
        ] {
            let ids = store
                .ids(side)
                .map_err(|e| MelderError::Other(anyhow::anyhow!(e)))?;
            *slot = crate::vectordb::build_or_load_store_index(
                &config.vector_backend,
                cache.filter(|path| !remote && !path.trim().is_empty()),
                &store,
                &ids,
                config,
                side == Side::A,
                encoder.as_ref(),
                None,
            )?;
        }
    }
    let crossmap = MemoryCrossMap::new();
    let result = run_batch(
        config,
        &store,
        index_a.as_deref(),
        index_b.as_deref(),
        &crossmap,
        &Exclusions::new(),
        None,
        false,
        None,
        None,
    )?;
    crate::output::producer::deliver_batch(&store, &crossmap, &result, None, &mut dispatcher)?;
    Ok(BatchReport {
        stats: result.stats,
    })
}

#[cfg(test)]
mod tests {
    use super::super::io::{BatchRows, Dataset, RelationshipRow};
    use super::*;
    use crate::models::Record;

    struct Source {
        rows: Option<Vec<Record>>,
        closed: bool,
    }
    impl BatchSource for Source {
        fn name(&self) -> &str {
            "test"
        }
        fn open(&mut self) -> Result<Vec<String>, String> {
            Ok(vec!["id".into(), "name".into()])
        }
        fn next_batch(&mut self) -> Result<Option<Vec<Record>>, String> {
            Ok(self.rows.take())
        }
        fn close(&mut self) -> Result<(), String> {
            self.closed = true;
            Ok(())
        }
    }
    #[derive(Default)]
    struct Sink {
        relationships: Vec<RelationshipRow>,
        unmatched: usize,
        finished: bool,
        fail: bool,
        aborted: bool,
    }
    impl BatchSink for Sink {
        fn name(&self) -> &str {
            "collect"
        }
        fn subscriptions(&self) -> Vec<Dataset> {
            vec![Dataset::Relationships, Dataset::Unmatched]
        }
        fn begin(&mut self, _: &[Dataset]) -> Result<(), String> {
            Ok(())
        }
        fn write_batch(&mut self, rows: BatchRows<'_>) -> Result<(), String> {
            if self.fail {
                return Err("injected write failure".into());
            }
            match rows {
                BatchRows::Relationships(rows) => self.relationships.extend_from_slice(rows),
                BatchRows::Unmatched(rows) => self.unmatched += rows.len(),
                _ => return Err("unexpected dataset".into()),
            }
            Ok(())
        }
        fn finish(&mut self) -> Result<(), String> {
            self.finished = true;
            Ok(())
        }
        fn abort(&mut self) -> Result<(), String> {
            self.aborted = true;
            Ok(())
        }
    }
    fn make_source(id: &str, name: &str) -> Source {
        Source {
            rows: Some(vec![Record::from([
                ("id".into(), id.into()),
                ("name".into(), name.into()),
            ])]),
            closed: false,
        }
    }
    fn make_job(strategy: &str) -> Result<BatchJob, Box<dyn std::error::Error>> {
        Ok(BatchJob::new(make_config(strategy)?)?)
    }
    fn make_config(strategy: &str) -> Result<crate::config::Config, Box<dyn std::error::Error>> {
        Ok(serde_yaml::from_str(&format!(
            r#"
job: {{ name: native }}
datasets:
  a: {{ id_field: id }}
  b: {{ id_field: id }}
vector_backend: flat
blocking: {{ enabled: false }}
batch: {{ assignment: {{ strategy: {strategy} }} }}
match_fields:
  - {{ field_a: name, field_b: name, method: fuzzy, weight: 0.95 }}
  - {{ method: bm25, weight: 0.05 }}
thresholds: {{ auto_match: 0.9, review_floor: 0.5 }}
"#
        ))?)
    }
    #[test]
    fn native_remote_embeddings_are_cold_and_path_independent()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let mut config = make_config("graph")?;
        config.match_fields.truncate(1);
        config.match_fields[0].method = crate::config::MatchMethod::Embedding;
        config.match_fields[0].weight = 1.0;
        config.embeddings.model.clear();
        config.embeddings.remote_encoder_cmd = Some(format!(
            "python3 '{}/tests/fixtures/stub_encoder.py' --vector-dim 16",
            env!("CARGO_MANIFEST_DIR")
        ));
        config.performance.encoder_pool_size = Some(1);
        config.embeddings.a_cache_dir = dir.path().to_string_lossy().into_owned();
        config.embeddings.b_cache_dir = Some(config.embeddings.a_cache_dir.clone());
        // Even a valid but unrelated source path must not authorize reuse.
        config.datasets.a.path = format!(
            "{}/tests/fixtures/stub_encoder.py",
            env!("CARGO_MANIFEST_DIR")
        );
        let job = BatchJob::new(config)?;
        for name in ["Acme", "Changed"] {
            let mut a = make_source("a", name);
            let mut b = make_source("b", name);
            let mut sink = Sink::default();
            let report = run_batch_with_io(&job, &mut a, &mut b, &mut [&mut sink])?;
            assert_eq!(
                report.stats.auto_matched, 1,
                "remote embedding pipeline matches identical text"
            );
        }
        assert_eq!(
            std::fs::read_dir(dir.path())?.count(),
            0,
            "remote identity is ambiguous: no cache reused or published"
        );
        Ok(())
    }

    #[test]
    fn native_file_inputs_share_compatibility_parser() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let a_path = dir.path().join("a.csv");
        let b_path = dir.path().join("b.jsonl");
        std::fs::write(&a_path, "id,name\n 001 ,Acme\n")?;
        std::fs::write(&b_path, "{\"id\":\"002\",\"name\":\"Acme\"}\n")?;
        for strategy in ["graph", "greedy"] {
            let mut a = crate::data::FileBatchSource::new(&a_path, "id", &[], None);
            let mut b = crate::data::FileBatchSource::new(&b_path, "id", &[], None);
            let mut sink = Sink::default();
            let report = run_batch_with_io(&make_job(strategy)?, &mut a, &mut b, &mut [&mut sink])?;
            assert_eq!(
                report.stats.auto_matched, 1,
                "file sources use shared matching"
            );
            assert_eq!(sink.relationships[0].a_id, "001", "trimmed key preserved");
        }
        Ok(())
    }

    #[test]
    fn native_empty_unmatched_and_duplicate() -> Result<(), Box<dyn std::error::Error>> {
        let job = make_job("graph")?;
        let mut a = Source {
            rows: None,
            closed: false,
        };
        let mut b = make_source("b", "Acme");
        let mut sink = Sink::default();
        let report = run_batch_with_io(&job, &mut a, &mut b, &mut [&mut sink])?;
        assert_eq!(
            report.stats.no_match, 1,
            "empty reference produces no match"
        );
        assert_eq!(sink.unmatched, 1, "unmatched B is delivered");
        assert!(
            sink.finished && a.closed && b.closed,
            "empty source still closes"
        );
        let mut a = make_source("dup", "Acme");
        let row = a
            .rows
            .as_ref()
            .and_then(|rows| rows.first())
            .cloned()
            .ok_or("missing fixture")?;
        a.rows.as_mut().ok_or("missing fixture")?.push(row);
        let mut b = make_source("b", "Acme");
        let mut sink = Sink::default();
        assert!(
            matches!(
                run_batch_with_io(&job, &mut a, &mut b, &mut [&mut sink]),
                Err(BatchError::Io(_))
            ),
            "duplicate rejected"
        );
        assert!(
            a.closed && !b.closed && !sink.finished,
            "insertion failure closes active source without opening B or sinks"
        );
        Ok(())
    }

    #[test]
    fn native_matching_and_delivery_failure() -> Result<(), Box<dyn std::error::Error>> {
        for strategy in ["graph", "greedy"] {
            let job = make_job(strategy)?;
            assert!(
                job.config().datasets.a.path.is_empty(),
                "native job needs no path"
            );
            for fail in [false, true] {
                let mut a = make_source("001", "Acme");
                let mut b = make_source("002", "Acme");
                let mut sink = Sink {
                    fail,
                    ..Sink::default()
                };
                let result = run_batch_with_io(&job, &mut a, &mut b, &mut [&mut sink]);
                assert!(a.closed && b.closed, "sources closed before delivery");
                if fail {
                    assert!(
                        matches!(result, Err(BatchError::Io(_))),
                        "delivery failure propagated"
                    );
                    assert!(sink.aborted && !sink.finished, "failed sink aborted");
                } else {
                    let report = result?;
                    assert_eq!(report.stats.auto_matched, 1, "shared engine accepted pair");
                    assert_eq!(sink.relationships.len(), 1, "one delivered relationship");
                    assert_eq!(
                        sink.relationships[0].a_id, "001",
                        "string identity preserved"
                    );
                    assert!(sink.finished, "successful sink finished");
                }
            }
        }
        Ok(())
    }
}
