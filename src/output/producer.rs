//! Subscription-aware delivery from completed batch state without record snapshots.

use std::collections::HashMap;
use std::path::Path;

use crate::batch::BatchResult;
use crate::batch::io::{
    BatchRows, Dataset, Dispatcher, IoError, IoStage, RelationshipRow, UnmatchedRow,
};
use crate::crossmap::CrossMapOps;
use crate::models::Side;
use crate::store::RecordStore;

/// Deliver completed assignment state. The caller must hold the completed-run
/// gate (including WAL completion validation) before invoking this function.
/// No scoring, CrossMap mutation or durable-state publication occurs here.
/// Records remain borrowed from the owning store; only bounded output batches
/// and an index of existing result decisions are allocated.
pub fn deliver_batch(
    store: &dyn RecordStore,
    crossmap: &dyn CrossMapOps,
    result: &BatchResult,
    evidence: Option<&Path>,
    dispatcher: &mut Dispatcher<'_, '_>,
) -> Result<(), IoError> {
    deliver_batch_with_best(
        store,
        crossmap,
        result,
        evidence,
        &HashMap::new(),
        Some("crossmap"),
        dispatcher,
    )
}

/// Deliver replay state while retaining historical unmatched best identifiers.
pub fn deliver_batch_with_best(
    store: &dyn RecordStore,
    crossmap: &dyn CrossMapOps,
    result: &BatchResult,
    evidence: Option<&Path>,
    best_ids: &HashMap<String, String>,
    protected_reason: Option<&str>,
    dispatcher: &mut Dispatcher<'_, '_>,
) -> Result<(), IoError> {
    let error = |message: String| IoError::new("batch-output", IoStage::Write, message);
    if (dispatcher.wants(Dataset::CandidateEdges) || dispatcher.wants(Dataset::FieldScores))
        && evidence.is_none()
    {
        return Err(IoError::new(
            "batch-output",
            IoStage::Validate,
            "run-associated scoring log required",
        ));
    }
    dispatcher.deliver(|dispatch| {
        let relationships = dispatch.wants(Dataset::Relationships);
        let unmatched = dispatch.wants(Dataset::Unmatched);
        if relationships || unmatched {
            let matched: HashMap<_, _> = result
                .matched
                .iter()
                .map(|r| (r.query_id.as_str(), r))
                .collect();
            let reviews: HashMap<_, _> = result
                .review
                .iter()
                .map(|r| (r.query_id.as_str(), r))
                .collect();
            let misses: HashMap<_, _> = result
                .unmatched
                .iter()
                .map(|(id, _, score)| (id.as_str(), *score))
                .collect();
            let processed: Option<std::collections::HashSet<_>> = result
                .processed_graph_b
                .as_ref()
                .map(|ids| ids.iter().map(String::as_str).collect());
            let mut rels = Vec::with_capacity(512);
            let mut absent = Vec::with_capacity(512);
            // Membership is authoritative even for protected endpoints absent
            // from the current B dataset. Pages release backend locks before sinks.
            if relationships {
                let mut cursor = None;
                loop {
                    let page = crossmap
                        .pairs_page(cursor.as_deref(), 512)
                        .map_err(|e| error(e.to_string()))?;
                    if page.is_empty() {
                        break;
                    }
                    for (a_id, b_id) in &page {
                        let detail = matched
                            .get(b_id.as_str())
                            .copied()
                            .filter(|r| r.matched_id == *a_id);
                        rels.push(RelationshipRow {
                            a_id: a_id.clone(),
                            b_id: b_id.clone(),
                            score: detail.map(|r| r.score),
                            rank: detail.and_then(|r| r.rank),
                            relationship_type: "match".into(),
                            reason: detail.and_then(|r| r.reason.clone()).or_else(|| {
                                detail
                                    .is_none()
                                    .then(|| protected_reason.map(str::to_owned))
                                    .flatten()
                            }),
                        });
                    }
                    cursor = page.last().map(|(a, _)| a.clone());
                    dispatch.write(BatchRows::Relationships(&rels))?;
                    rels.clear();
                }
            }
            // Never invoke sinks under a store traversal lock: mapped sinks may
            // read this very store (and SQLite CrossMap shares its connection).
            let mut ids = store.ids(Side::B).map_err(|e| error(e.to_string()))?;
            ids.sort();
            for id in ids {
                let id = id.as_str();
                let accepted = crossmap.get_a(id);
                if accepted.is_some() {
                    continue; // Accepted rows were emitted exactly once from membership.
                }
                let review = reviews.get(id).copied();
                let in_scope = processed.as_ref().map_or_else(
                    || {
                        matched.contains_key(id)
                            || reviews.contains_key(id)
                            || misses.contains_key(id)
                    },
                    |ids| ids.contains(id),
                );
                if accepted.is_none() && !in_scope {
                    continue;
                }
                if let Some(a_id) = accepted
                    .as_deref()
                    .or_else(|| review.map(|r| r.matched_id.as_str()))
                {
                    if relationships {
                        let detail = if accepted.is_some() {
                            matched.get(id).copied().filter(|r| r.matched_id == a_id)
                        } else {
                            review
                        };
                        rels.push(RelationshipRow {
                            a_id: a_id.to_owned(),
                            b_id: id.to_owned(),
                            score: detail.map(|r| r.score),
                            rank: detail.and_then(|r| r.rank),
                            relationship_type: if accepted.is_some() {
                                "match"
                            } else {
                                "review"
                            }
                            .into(),
                            reason: detail.and_then(|r| r.reason.clone()).or_else(|| {
                                (detail.is_none() && accepted.is_some())
                                    .then(|| protected_reason.map(str::to_owned))
                                    .flatten()
                            }),
                        });
                        if rels.len() == 512 {
                            dispatch.write(BatchRows::Relationships(&rels))?;
                            rels.clear();
                        }
                    }
                } else if unmatched {
                    absent.push(UnmatchedRow {
                        side: Side::B,
                        id: id.to_owned(),
                        best_id: best_ids.get(id).cloned(),
                        best_score: misses.get(id).copied().flatten(),
                    });
                    if absent.len() == 512 {
                        dispatch.write(BatchRows::Unmatched(&absent))?;
                        absent.clear();
                    }
                }
            }
            if !rels.is_empty() {
                dispatch.write(BatchRows::Relationships(&rels))?;
            }
            if !absent.is_empty() {
                dispatch.write(BatchRows::Unmatched(&absent))?;
            }
        }
        if dispatch.wants(Dataset::CandidateEdges) || dispatch.wants(Dataset::FieldScores) {
            let path =
                evidence.ok_or_else(|| error("run-associated scoring log required".into()))?;
            super::shortlist::deliver(path, dispatch)?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::io::BatchSink;

    #[test]
    fn protected_pairs_without_b_records_are_delivered_once()
    -> Result<(), Box<dyn std::error::Error>> {
        struct Sink<'a> {
            cm: &'a dyn CrossMapOps,
            rows: Vec<(String, String, Option<String>)>,
        }
        impl BatchSink for Sink<'_> {
            fn name(&self) -> &str {
                "protected"
            }
            fn subscriptions(&self) -> Vec<Dataset> {
                vec![Dataset::Relationships]
            }
            fn begin(&mut self, _: &[Dataset]) -> Result<(), String> {
                Ok(())
            }
            fn write_batch(&mut self, rows: BatchRows<'_>) -> Result<(), String> {
                if let BatchRows::Relationships(rows) = rows {
                    for r in rows {
                        assert_eq!(
                            self.cm.get_a(&r.b_id).as_deref(),
                            Some(r.a_id.as_str()),
                            "sink can reenter backend"
                        );
                        self.rows
                            .push((r.a_id.clone(), r.b_id.clone(), r.reason.clone()));
                    }
                }
                Ok(())
            }
            fn finish(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn abort(&mut self) -> Result<(), String> {
                Ok(())
            }
        }
        let store = crate::store::memory::MemoryStore::new(&Default::default());
        store.insert(Side::B, "present", &Default::default())?;
        let cm = crate::crossmap::MemoryCrossMap::new();
        cm.claim("a2", "present");
        cm.claim("a1", "absent");
        let result = BatchResult {
            processed_graph_b: Some(vec![]),
            matched: vec![],
            review: vec![],
            unmatched: vec![],
            stats: crate::batch::BatchStats {
                assignment: None,
                total_b: 1,
                auto_matched: 0,
                review_count: 0,
                no_match: 0,
                skipped: 1,
                elapsed_secs: 0.0,
                scoring_elapsed_secs: 0.0,
            },
        };
        let mut sink = Sink {
            cm: &cm,
            rows: vec![],
        };
        {
            let mut sinks: [&mut dyn BatchSink; 1] = [&mut sink];
            deliver_batch(
                &store,
                &cm,
                &result,
                None,
                &mut Dispatcher::new(&mut sinks, false)?,
            )?;
        }
        assert_eq!(
            sink.rows,
            vec![
                ("a1".into(), "absent".into(), Some("crossmap".into())),
                ("a2".into(), "present".into(), Some("crossmap".into())),
            ],
            "protected pairs are ordered and not repeated during B traversal"
        );
        Ok(())
    }

    struct FailingSink {
        writes: usize,
        aborted: bool,
    }
    impl BatchSink for FailingSink {
        fn name(&self) -> &str {
            "failure-test"
        }
        fn subscriptions(&self) -> Vec<Dataset> {
            vec![Dataset::Unmatched]
        }
        fn begin(&mut self, _: &[Dataset]) -> Result<(), String> {
            Ok(())
        }
        fn write_batch(&mut self, _: BatchRows<'_>) -> Result<(), String> {
            self.writes += 1;
            Err("stop".into())
        }
        fn finish(&mut self) -> Result<(), String> {
            panic!("failed delivery must not finish")
        }
        fn abort(&mut self) -> Result<(), String> {
            self.aborted = true;
            Ok(())
        }
    }

    #[test]
    fn delivery_stops_on_first_failed_bounded_batch() -> Result<(), Box<dyn std::error::Error>> {
        let store = crate::store::memory::MemoryStore::new(&Default::default());
        let ids: Vec<_> = (0..1025).map(|n| n.to_string()).collect();
        for id in &ids {
            store.insert(Side::B, id, &Default::default())?;
        }
        let result = BatchResult {
            processed_graph_b: Some(ids),
            matched: Vec::new(),
            review: Vec::new(),
            unmatched: Vec::new(),
            stats: crate::batch::BatchStats {
                assignment: None,
                total_b: 1025,
                auto_matched: 0,
                review_count: 0,
                no_match: 1025,
                skipped: 0,
                elapsed_secs: 0.0,
                scoring_elapsed_secs: 0.0,
            },
        };
        let mut sink = FailingSink {
            writes: 0,
            aborted: false,
        };
        {
            let mut sinks: [&mut dyn BatchSink; 1] = [&mut sink];
            let mut dispatcher = Dispatcher::new(&mut sinks, false)?;
            assert!(
                deliver_batch(
                    &store,
                    &crate::crossmap::MemoryCrossMap::new(),
                    &result,
                    None,
                    &mut dispatcher
                )
                .is_err(),
                "sink failure must propagate"
            );
        }
        assert_eq!(sink.writes, 1, "no later batches after failure");
        assert!(sink.aborted, "failed sink must be aborted");
        Ok(())
    }
}
