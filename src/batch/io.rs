//! Arrow-free, synchronous batch connector contracts and delivery lifecycle.

use std::collections::HashSet;

use crate::models::{Record, Side};

/// Logical output datasets. Evidence is available only when explicitly captured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dataset {
    Relationships,
    Unmatched,
    CandidateEdges,
    FieldScores,
}

/// A relationship, including reviews and protected existing links.
#[derive(Clone, Debug)]
pub struct RelationshipRow {
    pub a_id: String,
    pub b_id: String,
    pub score: Option<f64>,
    pub rank: Option<u8>,
    pub relationship_type: String,
    pub reason: Option<String>,
}

/// An unmatched record and its optional best candidate.
#[derive(Clone, Debug)]
pub struct UnmatchedRow {
    pub side: Side,
    pub id: String,
    pub best_id: Option<String>,
    pub best_score: Option<f64>,
}

/// Full shortlist evidence; rank is the unsaturated one-based ordinal.
#[derive(Clone, Debug)]
pub struct CandidateEdgeRow {
    pub a_id: String,
    pub b_id: String,
    pub rank: i64,
    pub score: f64,
}

/// Per-field shortlist evidence.
#[derive(Clone, Debug)]
pub struct FieldScoreRow {
    pub a_id: String,
    pub b_id: String,
    pub field_a: String,
    pub field_b: String,
    pub method: String,
    pub score: f64,
    pub weight: f64,
}

/// Borrowed batches: returning from a write releases the borrow.
#[derive(Clone, Copy, Debug)]
pub enum BatchRows<'a> {
    Relationships(&'a [RelationshipRow]),
    Unmatched(&'a [UnmatchedRow]),
    CandidateEdges(&'a [CandidateEdgeRow]),
    FieldScores(&'a [FieldScoreRow]),
}

impl BatchRows<'_> {
    /// Dataset described by the typed rows, including an empty batch.
    pub fn dataset(&self) -> Dataset {
        match self {
            Self::Relationships(_) => Dataset::Relationships,
            Self::Unmatched(_) => Dataset::Unmatched,
            Self::CandidateEdges(_) => Dataset::CandidateEdges,
            Self::FieldScores(_) => Dataset::FieldScores,
        }
    }
}

/// Failure stage; connector messages must be safe to display (no credentials).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoStage {
    Validate,
    Open,
    Read,
    Insert,
    Close,
    Begin,
    Write,
    Finish,
    Abort,
}

/// First failure plus delivery state and secondary cleanup failures.
#[derive(Debug, thiserror::Error)]
#[error(
    "batch I/O {stage:?} failed at {connector} (side={side:?}, dataset={dataset:?}): {message}; finished={finished:?}, potentially_partial={potentially_partial:?}, cleanup failures={}", .cleanup.len()
)]
pub struct IoError {
    pub connector: Box<str>,
    pub side: Option<Side>,
    pub dataset: Option<Dataset>,
    pub stage: IoStage,
    pub message: String,
    pub finished: Vec<String>,
    pub potentially_partial: Vec<String>,
    pub cleanup: Vec<IoError>,
}

impl IoError {
    /// Construct a contextual failure without exposing connector internals.
    pub fn new(connector: impl Into<String>, stage: IoStage, message: impl Into<String>) -> Self {
        Self {
            connector: connector.into().into_boxed_str(),
            stage,
            message: message.into(),
            side: None,
            dataset: None,
            finished: Vec::new(),
            potentially_partial: Vec::new(),
            cleanup: Vec::new(),
        }
    }
}

/// Validation contract for a source. File parsers retain their historical
/// format-specific schema, ID and unbounded-record semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourcePolicy {
    Strict,
    File,
}

/// One-pass input. Open returns named UTF-8 columns even for empty sources.
/// Null non-ID values must be converted to empty strings by the adapter.
/// Batches must contain at most 4096 rows and 16 MiB of field names/values.
/// Close must release resources even after a failed open/read; Drop should also
/// release adapter-owned resources if its caller unwinds.
pub trait BatchSource {
    /// Validation policy; custom connectors default to the bounded strict contract.
    fn policy(&self) -> SourcePolicy {
        SourcePolicy::Strict
    }
    /// Safe diagnostic name (not a connection string).
    fn name(&self) -> &str;
    /// Lazily open and return column names.
    fn open(&mut self) -> Result<Vec<String>, String>;
    /// Pull one bounded batch, or EOF. Empty batches do not imply EOF.
    fn next_batch(&mut self) -> Result<Option<Vec<Record>>, String>;
    /// Release resources on every terminal path.
    fn close(&mut self) -> Result<(), String>;
}

/// Ingest once without read-ahead; insertion failures stop upstream immediately.
/// Duplicate IDs are passed through in source order to the owning store policy.
pub fn ingest_source(
    source: &mut dyn BatchSource,
    side: Side,
    id_field: &str,
    mut insert: impl FnMut(String, Record) -> Result<(), String>,
) -> Result<(), IoError> {
    ingest_source_chunks(source, side, id_field, |rows| {
        for (id, record) in rows {
            insert(id, record)?;
        }
        Ok(())
    })
    .map(|_| ())
}

/// Validate and deliver bounded, fallible chunks; close errors remain load errors.
pub fn ingest_source_chunks(
    source: &mut dyn BatchSource,
    side: Side,
    id_field: &str,
    mut insert: impl FnMut(Vec<(String, Record)>) -> Result<(), String>,
) -> Result<usize, IoError> {
    let mut count = 0;
    let name = source.name().to_owned();
    let strict = source.policy() == SourcePolicy::Strict;
    let error = |stage, message| {
        let mut error = IoError::new(&name, stage, message);
        error.side = Some(side);
        error
    };
    let result = (|| {
        let schema = source.open().map_err(|e| error(IoStage::Open, e))?;
        let fields: HashSet<_> = schema.iter().collect();
        if strict && (fields.len() != schema.len() || !schema.iter().any(|f| f == id_field)) {
            return Err(error(IoStage::Validate, "invalid source schema".into()));
        }
        while let Some(batch) = source.next_batch().map_err(|e| error(IoStage::Read, e))? {
            let bytes = batch
                .iter()
                .flat_map(|r| r.iter())
                .try_fold(0usize, |n, (k, v)| {
                    n.checked_add(k.len())?.checked_add(v.len())
                });
            if strict && (batch.len() > 4096 || bytes.is_none_or(|n| n > 16 * 1024 * 1024)) {
                return Err(error(
                    IoStage::Validate,
                    "source batch exceeds limits".into(),
                ));
            }
            let mut rows = Vec::with_capacity(batch.len());
            for record in batch {
                if strict
                    && (record.len() != fields.len() || record.keys().any(|k| !fields.contains(k)))
                {
                    return Err(error(IoStage::Validate, "source schema drift".into()));
                }
                let id = record
                    .get(id_field)
                    .filter(|s| !strict || !s.is_empty())
                    .map(|s| {
                        if strict {
                            s.clone()
                        } else {
                            s.trim().to_owned()
                        }
                    })
                    .ok_or_else(|| error(IoStage::Validate, "missing or empty ID".into()))?;
                rows.push((id, record));
            }
            let len = rows.len();
            insert(rows).map_err(|e| error(IoStage::Insert, e))?;
            count += len;
        }
        Ok(())
    })();
    let close = source.close().map_err(|e| error(IoStage::Close, e));
    match (result, close) {
        (Err(mut primary), Err(cleanup)) => {
            primary.cleanup.push(cleanup);
            Err(primary)
        }
        (Err(primary), _) => Err(primary),
        (Ok(()), close) => close.map(|()| count),
    }
}

/// Synchronous sink. Implementations own any internal buffering limits.
/// Begin receives the typed logical schemas even when no rows will be written.
pub trait BatchSink {
    /// Safe diagnostic name.
    fn name(&self) -> &str;
    /// Supported schema subscriptions, frozen when the dispatcher is constructed.
    fn subscriptions(&self) -> Vec<Dataset>;
    /// Start delivery; abort must also be safe if this partially fails.
    fn begin(&mut self, datasets: &[Dataset]) -> Result<(), String>;
    /// Consume borrowed rows synchronously without retaining the borrow.
    fn write_batch(&mut self, rows: BatchRows<'_>) -> Result<(), String>;
    /// Complete publication; errors are not silently ignored.
    fn finish(&mut self) -> Result<(), String>;
    /// Best-effort cleanup, never called after successful finish.
    fn abort(&mut self) -> Result<(), String>;
}

#[derive(Clone, Copy, PartialEq)]
enum SinkState {
    Pending,
    Begun,
    Finished,
    Aborted,
}

/// Stable-order fan-out with synchronous backpressure and no delivery queue.
pub struct Dispatcher<'a, 'b> {
    sinks: &'a mut [&'b mut dyn BatchSink],
    subscriptions: Vec<Vec<Dataset>>,
    states: Vec<SinkState>,
    failure: Option<IoError>,
    used: bool,
}

impl<'a, 'b> Dispatcher<'a, 'b> {
    /// Validate subscriptions before opening any sink or doing matching work.
    pub fn new(sinks: &'a mut [&'b mut dyn BatchSink], evidence: bool) -> Result<Self, IoError> {
        let subscriptions: Vec<_> = sinks.iter().map(|s| s.subscriptions()).collect();
        for (sink, datasets) in sinks.iter().zip(&subscriptions) {
            if let Some(dataset) = datasets
                .iter()
                .find(|d| !evidence && matches!(d, Dataset::CandidateEdges | Dataset::FieldScores))
            {
                let mut error = IoError::new(
                    sink.name(),
                    IoStage::Validate,
                    "evidence capture is disabled",
                );
                error.dataset = Some(*dataset);
                return Err(error);
            }
        }
        let states = vec![SinkState::Pending; sinks.len()];
        Ok(Self {
            sinks,
            subscriptions,
            states,
            failure: None,
            used: false,
        })
    }

    /// Whether producing this dataset is necessary.
    pub fn wants(&self, dataset: Dataset) -> bool {
        self.subscriptions.iter().any(|s| s.contains(&dataset))
    }

    /// Begin, produce once, then finish. Failure aborts all unfinished sinks.
    /// Call only after the runner's assignment/publication completion gate.
    pub fn deliver(
        &mut self,
        produce: impl FnOnce(&mut Self) -> Result<(), IoError>,
    ) -> Result<(), IoError> {
        if self.used {
            return Err(IoError::new(
                "dispatcher",
                IoStage::Begin,
                "delivery is one-shot",
            ));
        }
        self.used = true;
        let result = (|| {
            for i in 0..self.sinks.len() {
                if self.subscriptions[i].is_empty() {
                    continue;
                }
                self.states[i] = SinkState::Begun;
                self.sinks[i]
                    .begin(&self.subscriptions[i])
                    .map_err(|e| IoError::new(self.sinks[i].name(), IoStage::Begin, e))?;
            }
            let produced = produce(self);
            if let Some(error) = self.failure.take() {
                return Err(error);
            }
            produced?;
            for i in 0..self.sinks.len() {
                if self.states[i] != SinkState::Begun {
                    continue;
                }
                self.sinks[i]
                    .finish()
                    .map_err(|e| IoError::new(self.sinks[i].name(), IoStage::Finish, e))?;
                self.states[i] = SinkState::Finished;
            }
            Ok(())
        })();
        result.map_err(|mut error| {
            for i in 0..self.sinks.len() {
                if self.states[i] == SinkState::Finished {
                    error.finished.push(self.sinks[i].name().into());
                }
                if self.states[i] == SinkState::Begun {
                    error.potentially_partial.push(self.sinks[i].name().into());
                    self.states[i] = SinkState::Aborted;
                    if let Err(e) = self.sinks[i].abort() {
                        error
                            .cleanup
                            .push(IoError::new(self.sinks[i].name(), IoStage::Abort, e));
                    }
                }
            }
            error
        })
    }

    /// Write to subscribers in configuration order. Never retries a write.
    pub fn write(&mut self, rows: BatchRows<'_>) -> Result<(), IoError> {
        if self.failure.is_some()
            || !self.used
            || self
                .states
                .iter()
                .any(|s| matches!(s, SinkState::Finished | SinkState::Aborted))
        {
            return Err(IoError::new(
                "dispatcher",
                IoStage::Write,
                "delivery is not writable",
            ));
        }
        for i in 0..self.sinks.len() {
            if !self.subscriptions[i].contains(&rows.dataset()) {
                continue;
            }
            if let Err(e) = self.sinks[i].write_batch(rows) {
                let mut error = IoError::new(self.sinks[i].name(), IoStage::Write, e);
                error.dataset = Some(rows.dataset());
                // Latch failure even if a producer mistakenly ignores this Result.
                self.failure = Some(IoError::new(&*error.connector, error.stage, &error.message));
                if let Some(latched) = &mut self.failure {
                    latched.dataset = error.dataset;
                }
                return Err(error);
            }
        }
        Ok(())
    }
}

impl Drop for Dispatcher<'_, '_> {
    fn drop(&mut self) {
        for i in 0..self.sinks.len() {
            if self.states[i] == SinkState::Begun {
                self.states[i] = SinkState::Aborted;
                let _ = self.sinks[i].abort();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::rc::Rc;
    use std::time::Duration;

    use super::*;

    struct Source {
        schema: Vec<String>,
        batches: VecDeque<Result<Option<Vec<Record>>, String>>,
        reads: usize,
        closed: bool,
        close_error: bool,
    }

    impl BatchSource for Source {
        fn name(&self) -> &str {
            "source"
        }
        fn open(&mut self) -> Result<Vec<String>, String> {
            Ok(self.schema.clone())
        }
        fn next_batch(&mut self) -> Result<Option<Vec<Record>>, String> {
            self.reads += 1;
            self.batches.pop_front().unwrap_or(Ok(None))
        }
        fn close(&mut self) -> Result<(), String> {
            self.closed = true;
            if self.close_error {
                Err("close".into())
            } else {
                Ok(())
            }
        }
    }

    fn make_source() -> Source {
        Source {
            schema: vec!["id".into()],
            batches: VecDeque::new(),
            reads: 0,
            closed: false,
            close_error: false,
        }
    }

    #[test]
    fn empty_source_and_empty_batch_are_not_the_same() {
        let mut source = make_source();
        source.batches.push_back(Ok(Some(Vec::new())));
        let result = ingest_source(&mut source, Side::A, "id", |_, _| panic!("empty input"));
        assert!(result.is_ok(), "empty schema-bearing input must succeed");
        assert!(
            source.closed && source.reads == 2,
            "must pull through empty batch and close"
        );
    }

    #[test]
    fn ingestion_stops_on_insert_failure_and_preserves_cleanup_error() {
        let mut source = make_source();
        let record = Record::from([("id".into(), "001".into())]);
        source.batches.push_back(Ok(Some(vec![record])));
        source.close_error = true;
        let error = ingest_source(&mut source, Side::B, "id", |id, _| {
            assert_eq!(id, "001", "IDs preserve leading zeros");
            Err("insert".into())
        })
        .expect_err("insert must fail");
        assert_eq!(error.stage, IoStage::Insert);
        assert_eq!(error.side, Some(Side::B));
        assert_eq!(error.cleanup.len(), 1);
        assert!(
            source.closed && source.reads == 1,
            "no read-ahead after failure"
        );
    }

    #[test]
    fn source_errors_and_schema_drift_close_resources() {
        for mode in 0..4 {
            let mut source = make_source();
            match mode {
                0 => source.schema.clear(),
                1 => source.batches.push_back(Err("late read".into())),
                2 => source.batches.push_back(Ok(Some(vec![Record::new()]))),
                _ => source.close_error = true,
            }
            assert!(
                ingest_source(&mut source, Side::A, "id", |_, _| Ok(())).is_err(),
                "mode {mode} must fail"
            );
            assert!(source.closed, "mode {mode} must close");
        }
    }

    struct Sink {
        name: &'static str,
        datasets: Vec<Dataset>,
        events: Rc<RefCell<Vec<String>>>,
        fail: Option<IoStage>,
        abort_fail: bool,
        slow: bool,
    }

    impl Sink {
        fn event(&self, stage: IoStage) -> Result<(), String> {
            if self.slow {
                std::thread::sleep(Duration::from_millis(1));
            }
            self.events
                .borrow_mut()
                .push(format!("{}:{stage:?}", self.name));
            if self.fail == Some(stage) || (stage == IoStage::Abort && self.abort_fail) {
                Err("injected".into())
            } else {
                Ok(())
            }
        }
    }

    impl BatchSink for Sink {
        fn name(&self) -> &str {
            self.name
        }
        fn subscriptions(&self) -> Vec<Dataset> {
            self.datasets.clone()
        }
        fn begin(&mut self, _: &[Dataset]) -> Result<(), String> {
            self.event(IoStage::Begin)
        }
        fn write_batch(&mut self, _: BatchRows<'_>) -> Result<(), String> {
            self.event(IoStage::Write)
        }
        fn finish(&mut self) -> Result<(), String> {
            self.event(IoStage::Finish)
        }
        fn abort(&mut self) -> Result<(), String> {
            self.event(IoStage::Abort)
        }
    }

    fn make_sink(name: &'static str, events: &Rc<RefCell<Vec<String>>>) -> Sink {
        Sink {
            name,
            datasets: vec![Dataset::Relationships],
            events: events.clone(),
            fail: None,
            abort_fail: false,
            slow: false,
        }
    }

    #[test]
    fn slow_fanout_is_ordered_and_unsubscribed_work_is_skipped() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut a = make_sink("a", &events);
        a.slow = true;
        let mut b = make_sink("b", &events);
        let mut sinks: [&mut dyn BatchSink; 2] = [&mut a, &mut b];
        let mut dispatcher = Dispatcher::new(&mut sinks, false).expect("valid subscriptions");
        assert!(!dispatcher.wants(Dataset::Unmatched));
        dispatcher
            .deliver(|d| {
                d.write(BatchRows::Unmatched(&[]))?;
                d.write(BatchRows::Relationships(&[]))?;
                assert_eq!(
                    &*events.borrow(),
                    &["a:Begin", "b:Begin", "a:Write", "b:Write"],
                    "writes return only after synchronous subscribers complete"
                );
                Ok(())
            })
            .expect("delivery succeeds");
        drop(dispatcher);
        assert_eq!(
            &*events.borrow(),
            &[
                "a:Begin", "b:Begin", "a:Write", "b:Write", "a:Finish", "b:Finish"
            ]
        );
    }

    #[test]
    fn evidence_rejected_before_begin_and_empty_delivery_finishes() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut sink = make_sink("a", &events);
        sink.datasets = vec![Dataset::CandidateEdges];
        let mut sinks: [&mut dyn BatchSink; 1] = [&mut sink];
        assert!(
            Dispatcher::new(&mut sinks, false).is_err(),
            "evidence must not enable capture"
        );
        assert!(events.borrow().is_empty());
        Dispatcher::new(&mut sinks, true)
            .expect("capture enabled")
            .deliver(|_| Ok(()))
            .expect("empty output succeeds");
        assert_eq!(&*events.borrow(), &["a:Begin", "a:Finish"]);
    }

    #[test]
    fn failures_abort_unfinished_and_report_partial_completion() {
        for stage in [IoStage::Begin, IoStage::Write, IoStage::Finish] {
            let events = Rc::new(RefCell::new(Vec::new()));
            let mut a = make_sink("a", &events);
            let mut b = make_sink("b", &events);
            b.fail = Some(stage);
            b.abort_fail = true;
            let mut sinks: [&mut dyn BatchSink; 2] = [&mut a, &mut b];
            let mut d = Dispatcher::new(&mut sinks, false).expect("valid subscriptions");
            let error = d
                .deliver(|d| d.write(BatchRows::Relationships(&[])))
                .expect_err("injected failure");
            assert_eq!(error.stage, stage);
            assert_eq!(error.cleanup.len(), 1, "abort errors retained");
            assert!(error.potentially_partial.contains(&"b".into()));
            if stage == IoStage::Finish {
                assert_eq!(error.finished, vec!["a"]);
                assert!(
                    !events.borrow().contains(&"a:Abort".into()),
                    "finished sinks never abort"
                );
            }
        }
    }

    #[test]
    fn ignored_write_failure_is_latched() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut sink = make_sink("a", &events);
        sink.fail = Some(IoStage::Write);
        let mut sinks: [&mut dyn BatchSink; 1] = [&mut sink];
        let error = Dispatcher::new(&mut sinks, false)
            .expect("valid subscriptions")
            .deliver(|d| {
                let _ = d.write(BatchRows::Relationships(&[]));
                Ok(())
            })
            .expect_err("ignored failure still fails delivery");
        assert_eq!(error.dataset, Some(Dataset::Relationships));
    }

    #[test]
    fn unwinding_producer_aborts_begun_sinks_on_drop() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut sink = make_sink("a", &events);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut sinks: [&mut dyn BatchSink; 1] = [&mut sink];
            let mut d = Dispatcher::new(&mut sinks, false).expect("valid subscriptions");
            let _ = d.deliver(|_| panic!("producer panicked"));
        }));
        assert_eq!(&*events.borrow(), &["a:Begin", "a:Abort"]);
    }
}
