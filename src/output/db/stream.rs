//! Transactional streaming SQLite output with staged replacement.

use std::path::PathBuf;

use rusqlite::{Connection, params};

use crate::batch::io::{BatchRows, BatchSink, Dataset};
use crate::models::{Record, Side};
use crate::output::manifest::OutputManifest;
use crate::store::sqlite::record_column;

type SnapshotCursor = Box<dyn Iterator<Item = Result<(Side, String, Record), String>>>;

/// Persistent output adapter. Call `begin`, stream both record snapshots with
/// `write_records`, deliver logical batches, then `finish` (or `abort`).
/// Existing destinations are replaced only after successful staging.
/// Only the current borrowed batch is retained; SQLite owns transaction storage.
pub struct SqliteBatchSink {
    path: PathBuf,
    temporary: Option<PathBuf>,
    conn: Option<Connection>,
    manifest: OutputManifest,
    evidence: bool,
    replay_candidate_relationships: bool,
    field_scores: bool,
    finished: bool,
    snapshot_source: Option<SnapshotCursor>,
}

impl SqliteBatchSink {
    /// Configure output without opening or changing any files. Evidence must
    /// agree with dispatcher capture configuration. Record snapshots are supplied
    /// incrementally after begin, and must include isolated records too.
    pub fn new(path: PathBuf, manifest: OutputManifest, evidence: bool) -> Self {
        Self {
            path,
            temporary: None,
            conn: None,
            manifest,
            evidence,
            replay_candidate_relationships: false,
            field_scores: false,
            finished: false,
            snapshot_source: None,
        }
    }

    /// Preserve candidate relationships in the historical WAL-derived output layout only.
    pub(crate) fn with_replay_projection(mut self, replay: bool) -> Self {
        self.replay_candidate_relationships = replay;
        self
    }

    /// Store the legacy detail of selected relationships independently of full shortlist capture.
    pub(crate) fn write_selected_fields(
        &mut self,
        rows: &[crate::batch::io::FieldScoreRow],
    ) -> Result<(), String> {
        let conn = self.conn.as_ref().ok_or("sink not begun")?;
        let mut statement = conn
            .prepare_cached("INSERT INTO field_scores VALUES (?1,?2,?3,?4,?5,?6,?7)")
            .map_err(|e| e.to_string())?;
        for r in rows {
            statement
                .execute(params![
                    r.a_id, r.b_id, r.field_a, r.field_b, r.method, r.score, r.weight
                ])
                .map_err(|e| e.to_string())?;
        }
        self.field_scores |= !rows.is_empty();
        Ok(())
    }

    /// Attach a lazy snapshot cursor for dispatcher integration. It is drained
    /// during begin without accumulating records; include both sides and isolates.
    pub fn with_snapshots(
        mut self,
        records: impl Iterator<Item = Result<(Side, String, Record), String>> + 'static,
    ) -> Self {
        self.snapshot_source = Some(Box::new(records));
        self
    }

    /// Insert a borrowed snapshot batch with internal IDs separate from payload IDs.
    /// The caller controls batch bounds; no record collection is accumulated here.
    pub fn write_records<'a>(
        &mut self,
        side: Side,
        records: impl IntoIterator<Item = (&'a str, &'a Record)>,
    ) -> Result<(), String> {
        let conn = self.conn.as_ref().ok_or("sink not begun")?;
        let (table, id, fields) = match side {
            Side::A => (
                "a_records",
                &self.manifest.a_id_field,
                &self.manifest.a_fields,
            ),
            Side::B => (
                "b_records",
                &self.manifest.b_id_field,
                &self.manifest.b_fields,
            ),
        };
        let mut columns = vec!["id".to_owned()];
        columns.extend(super::record_payload_fields(id, fields).map(|f| record_column(f, fields)));
        let sql = format!(
            "INSERT OR REPLACE INTO {table} ({}) VALUES ({})",
            columns.join(","),
            vec!["?"; columns.len()].join(",")
        );
        let mut stmt = conn.prepare_cached(&sql).map_err(|e| e.to_string())?;
        for (key, record) in records {
            let mut values = vec![key];
            values.extend(
                super::record_payload_fields(id, fields)
                    .map(|f| record.get(f).map(String::as_str).unwrap_or_default()),
            );
            stmt.execute(rusqlite::params_from_iter(values))
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

impl BatchSink for SqliteBatchSink {
    fn name(&self) -> &str {
        "sqlite-output"
    }
    fn subscriptions(&self) -> Vec<Dataset> {
        let mut datasets = vec![Dataset::Relationships, Dataset::Unmatched];
        if self.evidence {
            datasets.extend([Dataset::CandidateEdges, Dataset::FieldScores]);
        }
        datasets
    }
    fn begin(&mut self, datasets: &[Dataset]) -> Result<(), String> {
        if self.conn.is_some() || self.temporary.is_some() || self.finished {
            return Err("sink already begun".into());
        }
        if datasets != self.subscriptions() {
            return Err("unexpected dataset subscriptions".into());
        }
        let parent = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos();
        let temporary = parent.join(format!(".melder-output-{}-{nonce}.db", std::process::id()));
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|e| e.to_string())?;
        self.temporary = Some(temporary);
        let conn = Connection::open(self.temporary.as_ref().expect("temporary just created"))
            .map_err(|e| e.to_string())?;
        self.conn = Some(conn);
        let conn = self.conn.as_ref().expect("connection just opened");
        let initialize = || -> rusqlite::Result<()> {
            conn.execute_batch("PRAGMA journal_mode=DELETE; PRAGMA synchronous=FULL; PRAGMA foreign_keys=OFF; BEGIN IMMEDIATE;")?;
            super::create_records_table(
                conn,
                "a_records",
                &self.manifest.a_id_field,
                &self.manifest.a_fields,
            )?;
            super::create_records_table(
                conn,
                "b_records",
                &self.manifest.b_id_field,
                &self.manifest.b_fields,
            )?;
            conn.execute_batch("CREATE TABLE relationships (a_id TEXT NOT NULL, b_id TEXT NOT NULL, score REAL, rank INTEGER, relationship_type TEXT NOT NULL, reason TEXT, PRIMARY KEY(a_id,b_id));
                CREATE INDEX idx_relationships_a ON relationships(a_id);
                CREATE INDEX idx_relationships_b ON relationships(b_id);
                CREATE INDEX idx_relationships_type ON relationships(relationship_type);
                CREATE INDEX idx_relationships_b_rank ON relationships(b_id,rank);
                CREATE TABLE metadata (key TEXT PRIMARY KEY,value TEXT);")?;
            if self.evidence {
                conn.execute_batch("CREATE TABLE candidate_edges (a_id TEXT NOT NULL,b_id TEXT NOT NULL,rank INTEGER NOT NULL,score REAL NOT NULL,PRIMARY KEY(a_id,b_id));")?;
            }
            let parent = if self.evidence {
                "candidate_edges"
            } else {
                "relationships"
            };
            conn.execute_batch(&format!("CREATE TABLE field_scores (a_id TEXT NOT NULL,b_id TEXT NOT NULL,field_a TEXT NOT NULL,field_b TEXT NOT NULL,method TEXT NOT NULL,score REAL NOT NULL,weight REAL NOT NULL,FOREIGN KEY(a_id,b_id) REFERENCES {parent}(a_id,b_id));
                CREATE INDEX idx_fscores_relationship ON field_scores(a_id,b_id);"))?;
            conn.execute_batch(include_str!("../views.sql"))
        };
        initialize().map_err(|e| e.to_string())?;
        if let Some(records) = self.snapshot_source.take() {
            for record in records {
                let (side, id, record) = record?;
                self.write_records(side, [(id.as_str(), &record)])?;
            }
        }
        Ok(())
    }
    fn write_batch(&mut self, rows: BatchRows<'_>) -> Result<(), String> {
        if !self.subscriptions().contains(&rows.dataset()) {
            return Err("unsubscribed dataset".into());
        }
        let conn = self.conn.as_ref().ok_or("sink not begun")?;
        let write = || -> rusqlite::Result<()> {
            match rows {
                BatchRows::Relationships(rows) => {
                    let mut stmt = conn.prepare_cached(
                        "INSERT OR REPLACE INTO relationships VALUES (?1,?2,?3,?4,?5,?6)",
                    )?;
                    for r in rows {
                        stmt.execute(params![
                            r.a_id,
                            r.b_id,
                            r.score,
                            r.rank,
                            r.relationship_type,
                            r.reason
                        ])?;
                    }
                }
                // Legacy unmatched views derive membership from records and relationships.
                BatchRows::Unmatched(_) => {}
                BatchRows::CandidateEdges(rows) => {
                    let mut stmt =
                        conn.prepare_cached("INSERT INTO candidate_edges VALUES (?1,?2,?3,?4)")?;
                    let mut candidate = self
                        .replay_candidate_relationships
                        .then(|| {
                            conn.prepare_cached(
                        "INSERT OR IGNORE INTO relationships VALUES (?1,?2,?3,?4,'candidate',NULL)",
                    )
                        })
                        .transpose()?;
                    for r in rows {
                        stmt.execute(params![r.a_id, r.b_id, r.rank, r.score])?;
                        if let Some(candidate) = candidate.as_mut() {
                            candidate.execute(params![r.a_id, r.b_id, r.score, r.rank])?;
                        }
                    }
                }
                BatchRows::FieldScores(rows) => {
                    let mut stmt = conn
                        .prepare_cached("INSERT INTO field_scores VALUES (?1,?2,?3,?4,?5,?6,?7)")?;
                    for r in rows {
                        stmt.execute(params![
                            r.a_id, r.b_id, r.field_a, r.field_b, r.method, r.score, r.weight
                        ])?;
                    }
                }
            }
            Ok(())
        };
        write().map_err(|e| e.to_string())?;
        if let BatchRows::FieldScores(rows) = rows {
            self.field_scores |= !rows.is_empty();
        }
        Ok(())
    }
    fn finish(&mut self) -> Result<(), String> {
        let conn = self.conn.as_ref().ok_or("sink not begun")?;
        let finish = || -> rusqlite::Result<()> {
            let a = conn.query_row("SELECT count(*) FROM a_records", [], |r| {
                r.get::<_, usize>(0)
            })?;
            let b = conn.query_row("SELECT count(*) FROM b_records", [], |r| {
                r.get::<_, usize>(0)
            })?;
            super::insert_metadata(
                conn,
                &self.manifest,
                a,
                b,
                self.evidence || self.field_scores,
            )?;
            conn.execute_batch("COMMIT")
        };
        finish().map_err(|e| e.to_string())?;
        if let Some(conn) = self.conn.take() {
            conn.close().map_err(|(_, e)| e.to_string())?;
        }
        // Replace the destination only once the complete staged database is closed.
        std::fs::rename(
            self.temporary.as_ref().ok_or("missing staging file")?,
            &self.path,
        )
        .map_err(|e| e.to_string())?;
        self.finished = true;
        if let Some(path) = self.temporary.take() {
            let _ = std::fs::remove_file(path);
        }
        Ok(())
    }
    fn abort(&mut self) -> Result<(), String> {
        self.conn.take(); // Closing rolls back an uncommitted transaction.
        if let Some(path) = self.temporary.take() {
            std::fs::remove_file(path).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_evidence_metadata_tracks_subscription() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        for evidence in [false, true] {
            let path = dir.path().join(format!("{evidence}.db"));
            let manifest = OutputManifest {
                mode: crate::config::Mode::Match,
                job_name: "empty".into(),
                a_id_field: "id".into(),
                b_id_field: "id".into(),
                a_fields: vec!["id".into()],
                b_fields: vec!["id".into()],
                auto_match: 0.9,
                review_floor: 0.7,
                min_score_gap: None,
                top_n: 5,
                model: String::new(),
            };
            let mut sink = SqliteBatchSink::new(path.clone(), manifest, evidence);
            sink.begin(&sink.subscriptions())?;
            sink.finish()?;
            let conn = rusqlite::Connection::open(path)?;
            let value: String = conn.query_row(
                "SELECT value FROM metadata WHERE key='scoring_log_enabled'",
                [],
                |r| r.get(0),
            )?;
            assert_eq!(
                value,
                evidence.to_string(),
                "empty evidence is still configured evidence"
            );
        }
        Ok(())
    }
}

impl Drop for SqliteBatchSink {
    fn drop(&mut self) {
        let _ = self.abort();
    }
}
