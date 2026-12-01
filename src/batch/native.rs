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
use crate::models::{MatchResult, Side};
use crate::store::{RecordStore, memory::MemoryStore};

use super::io::{
    BatchRows, BatchSink, BatchSource, Dataset, Dispatcher, IoError, RelationshipRow, UnmatchedRow,
    ingest_source,
};
use super::{BatchStats, run_batch};

fn project_relationship(result: &MatchResult) -> RelationshipRow {
    let (a_id, b_id) = match result.query_side {
        Side::A => (&result.query_id, &result.matched_id),
        Side::B => (&result.matched_id, &result.query_id),
    };
    RelationshipRow {
        a_id: a_id.clone(),
        b_id: b_id.clone(),
        score: Some(result.score),
        rank: result.rank,
        relationship_type: if result.classification == crate::models::Classification::Review {
            "review"
        } else {
            "match"
        }
        .into(),
        reason: result.reason.clone(),
    }
}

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
/// Supports relationships and unmatched delivery. Evidence, embeddings, durable
/// state, seeded links and file adapters are outside this initial API slice.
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
    let crossmap = MemoryCrossMap::new();
    let result = run_batch(
        config,
        &store,
        None,
        None,
        &crossmap,
        &Exclusions::new(),
        None,
        false,
        None,
        None,
    )?;
    dispatcher.deliver(|dispatch| {
        if dispatch.wants(Dataset::Relationships) {
            for chunk in result.matched.chunks(512) {
                let rows: Vec<RelationshipRow> = chunk.iter().map(project_relationship).collect();
                dispatch.write(BatchRows::Relationships(&rows))?;
            }
            for chunk in result.review.chunks(512) {
                let rows: Vec<RelationshipRow> = chunk.iter().map(project_relationship).collect();
                dispatch.write(BatchRows::Relationships(&rows))?;
            }
        }
        if dispatch.wants(Dataset::Unmatched) {
            for chunk in result.unmatched.chunks(512) {
                let rows: Vec<UnmatchedRow> = chunk
                    .iter()
                    .map(|(id, _, score)| UnmatchedRow {
                        side: Side::B,
                        id: id.clone(),
                        best_id: None,
                        best_score: *score,
                    })
                    .collect();
                dispatch.write(BatchRows::Unmatched(&rows))?;
            }
        }
        Ok(())
    })?;
    Ok(BatchReport {
        stats: result.stats,
    })
}

#[cfg(test)]
mod tests {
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
        Ok(BatchJob::new(serde_yaml::from_str(&format!(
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
        ))?)?)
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
