//! SQLite output DB builder.

use std::collections::HashMap;
use std::path::Path;

use rusqlite::Connection;

use crate::models::Record;
use crate::store::sqlite::record_column;

use super::build::Relationship;
use super::manifest::OutputManifest;

#[path = "db/stream.rs"]
mod stream;
pub use stream::SqliteBatchSink;

/// Build the output SQLite database.
///
/// Creates tables (a_records, b_records, relationships, field_scores, metadata),
/// populates them from the replayed match log state, adds indices and views.
/// Written to a `.tmp` file and renamed atomically on success.
pub fn build_db(
    path: &Path,
    a_records: &HashMap<String, Record>,
    b_records: &HashMap<String, Record>,
    relationships: &[Relationship],
    field_scores: &[super::build::FieldScoreRow],
    manifest: &OutputManifest,
) -> Result<(), Box<dyn std::error::Error>> {
    // Write directly to final path (no atomic rename — this is a write-once
    // output file, and rename can fail on network/cloud filesystems).
    if path.exists() {
        std::fs::remove_file(path)?;
    }

    let conn = Connection::open(path)?;
    conn.execute_batch(
        "PRAGMA journal_mode = DELETE; PRAGMA synchronous = NORMAL; PRAGMA foreign_keys = OFF;",
    )?;

    // --- a_records table (dynamic columns) ---
    create_records_table(&conn, "a_records", &manifest.a_id_field, &manifest.a_fields)?;
    insert_records(
        &conn,
        "a_records",
        &manifest.a_id_field,
        &manifest.a_fields,
        a_records,
    )?;

    // --- b_records table (dynamic columns) ---
    create_records_table(&conn, "b_records", &manifest.b_id_field, &manifest.b_fields)?;
    insert_records(
        &conn,
        "b_records",
        &manifest.b_id_field,
        &manifest.b_fields,
        b_records,
    )?;

    // --- relationships table ---
    conn.execute_batch(
        "CREATE TABLE relationships (
            a_id              TEXT    NOT NULL,
            b_id              TEXT    NOT NULL,
            score             REAL,
            rank              INTEGER,
            relationship_type TEXT    NOT NULL,
            reason            TEXT,
            PRIMARY KEY (a_id, b_id)
        )",
    )?;
    conn.execute_batch(
        "CREATE INDEX idx_relationships_a    ON relationships(a_id);
         CREATE INDEX idx_relationships_b    ON relationships(b_id);
         CREATE INDEX idx_relationships_type ON relationships(relationship_type);
         CREATE INDEX idx_relationships_b_rank ON relationships(b_id, rank);",
    )?;
    insert_relationships(&conn, relationships)?;

    // --- field_scores table (empty without scoring log) ---
    conn.execute_batch(
        "CREATE TABLE field_scores (
            a_id    TEXT NOT NULL,
            b_id    TEXT NOT NULL,
            field_a TEXT NOT NULL,
            field_b TEXT NOT NULL,
            method  TEXT NOT NULL,
            score   REAL NOT NULL,
            weight  REAL NOT NULL,
            FOREIGN KEY (a_id, b_id) REFERENCES relationships(a_id, b_id)
        );
        CREATE INDEX idx_fscores_relationship ON field_scores(a_id, b_id);",
    )?;
    let has_field_scores = !field_scores.is_empty();
    insert_field_scores(&conn, field_scores)?;

    // --- metadata table ---
    conn.execute_batch("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")?;
    insert_metadata(
        &conn,
        manifest,
        a_records.len(),
        b_records.len(),
        has_field_scores,
    )?;

    // --- views ---
    let views_sql = include_str!("views.sql");
    conn.execute_batch(views_sql)?;

    // Flush and close
    drop(conn);
    Ok(())
}

fn create_records_table(
    conn: &Connection,
    table: &str,
    id_field: &str,
    fields: &[String],
) -> rusqlite::Result<()> {
    // Always use "id" as the PK column so views work universally.
    // All other configured fields become additional columns.
    let mut cols = "id TEXT PRIMARY KEY".to_string();
    for f in record_payload_fields(id_field, fields) {
        cols.push_str(&format!(", {} TEXT", record_column(f, fields)));
    }
    conn.execute_batch(&format!("CREATE TABLE {table} ({cols})"))?;
    Ok(())
}

// If the input ID is itself called "id", its value is already stored in the PK.
fn record_payload_fields<'a>(
    id_field: &'a str,
    fields: &'a [String],
) -> impl Iterator<Item = &'a String> {
    fields
        .iter()
        .filter(move |f| !(f.as_str() == id_field && f.eq_ignore_ascii_case("id")))
}

fn insert_records(
    conn: &Connection,
    table: &str,
    id_field: &str,
    fields: &[String],
    records: &HashMap<String, Record>,
) -> rusqlite::Result<()> {
    if records.is_empty() {
        return Ok(());
    }

    // Build column list: id + all configured fields.
    let mut col_names = vec!["id".to_string()];
    for f in record_payload_fields(id_field, fields) {
        col_names.push(record_column(f, fields));
    }
    let placeholders: Vec<&str> = col_names.iter().map(|_| "?").collect();
    let sql = format!(
        "INSERT OR REPLACE INTO {} ({}) VALUES ({})",
        table,
        col_names.join(", "),
        placeholders.join(", ")
    );

    let tx = conn.unchecked_transaction()?;
    {
        let mut stmt = tx.prepare_cached(&sql)?;
        for (id, rec) in records {
            let mut params: Vec<String> = vec![id.clone()];
            for f in record_payload_fields(id_field, fields) {
                params.push(rec.get(f).cloned().unwrap_or_default());
            }
            let param_refs: Vec<&dyn rusqlite::types::ToSql> = params
                .iter()
                .map(|s| s as &dyn rusqlite::types::ToSql)
                .collect();
            stmt.execute(param_refs.as_slice())?;
        }
    }
    tx.commit()?;
    Ok(())
}

fn insert_relationships(conn: &Connection, relationships: &[Relationship]) -> rusqlite::Result<()> {
    if relationships.is_empty() {
        return Ok(());
    }

    let sql = "INSERT OR REPLACE INTO relationships \
               (a_id, b_id, score, rank, relationship_type, reason) \
               VALUES (?1, ?2, ?3, ?4, ?5, ?6)";
    let tx = conn.unchecked_transaction()?;
    {
        let mut stmt = tx.prepare_cached(sql)?;
        for rel in relationships {
            stmt.execute(rusqlite::params![
                rel.a_id,
                rel.b_id,
                rel.score,
                rel.rank,
                rel.relationship_type,
                rel.reason,
            ])?;
        }
    }
    tx.commit()?;
    Ok(())
}

fn insert_metadata(
    conn: &Connection,
    manifest: &OutputManifest,
    a_count: usize,
    b_count: usize,
    has_field_scores: bool,
) -> rusqlite::Result<()> {
    let sql = "INSERT INTO metadata (key, value) VALUES (?1, ?2)";
    let mut stmt = conn.prepare(sql)?;
    let pairs: Vec<(&str, String)> = vec![
        ("job_name", manifest.job_name.clone()),
        ("mode", format!("{:?}", manifest.mode)),
        ("auto_match_threshold", manifest.auto_match.to_string()),
        ("review_floor_threshold", manifest.review_floor.to_string()),
        (
            "min_score_gap",
            manifest
                .min_score_gap
                .map(|g| g.to_string())
                .unwrap_or_default(),
        ),
        ("model", manifest.model.clone()),
        ("top_n", manifest.top_n.to_string()),
        ("a_record_count", a_count.to_string()),
        ("b_record_count", b_count.to_string()),
        (
            "scoring_log_enabled",
            if has_field_scores { "true" } else { "false" }.to_string(),
        ),
        ("schema_version", "1".to_string()),
    ];
    for (k, v) in &pairs {
        stmt.execute(rusqlite::params![k, v])?;
    }
    Ok(())
}

fn insert_field_scores(
    conn: &Connection,
    field_scores: &[super::build::FieldScoreRow],
) -> rusqlite::Result<()> {
    if field_scores.is_empty() {
        return Ok(());
    }
    let sql = "INSERT INTO field_scores (a_id, b_id, field_a, field_b, method, score, weight) \
               VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)";
    let tx = conn.unchecked_transaction()?;
    {
        let mut stmt = tx.prepare_cached(sql)?;
        for fs in field_scores {
            stmt.execute(rusqlite::params![
                fs.a_id, fs.b_id, fs.field_a, fs.field_b, fs.method, fs.score, fs.weight,
            ])?;
        }
    }
    tx.commit()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::config::Mode;
    use crate::store::sqlite::record_column_name;

    #[test]
    fn streaming_matches_legacy_and_protects_publication() -> Result<(), Box<dyn std::error::Error>>
    {
        use crate::batch::io::{BatchRows, BatchSink, RelationshipRow};
        use crate::models::Side;

        let dir = tempfile::tempdir()?;
        let manifest = || OutputManifest {
            mode: Mode::Match,
            job_name: "stream".into(),
            a_id_field: "id".into(),
            b_id_field: "id".into(),
            a_fields: vec!["id".into(), "name".into()],
            b_fields: vec!["id".into(), "name".into()],
            auto_match: 0.9,
            review_floor: 0.7,
            min_score_gap: None,
            top_n: 5,
            model: String::new(),
        };
        let records = HashMap::from([(
            "one".to_owned(),
            Record::from([("id".into(), "one".into()), ("name".into(), "Alice".into())]),
        )]);
        let relationships = vec![Relationship {
            a_id: "one".into(),
            b_id: "one".into(),
            score: Some(0.95),
            rank: Some(1),
            relationship_type: "match".into(),
            reason: Some("selected".into()),
        }];
        let legacy = dir.path().join("legacy.db");
        build_db(
            &legacy,
            &records,
            &records,
            &relationships,
            &[],
            &manifest(),
        )?;
        let path = dir.path().join("stream.db");
        let mut sink = SqliteBatchSink::new(path.clone(), manifest(), false);
        sink.begin(&sink.subscriptions())?;
        for side in [Side::A, Side::B] {
            sink.write_records(side, records.iter().map(|(id, r)| (id.as_str(), r)))?;
        }
        let rows = relationships
            .iter()
            .map(|r| RelationshipRow {
                a_id: r.a_id.clone(),
                b_id: r.b_id.clone(),
                score: r.score,
                rank: r.rank,
                relationship_type: r.relationship_type.clone(),
                reason: r.reason.clone(),
            })
            .collect::<Vec<_>>();
        sink.write_batch(BatchRows::Relationships(&rows))?;
        assert!(!path.exists(), "uncommitted output must remain invisible");
        sink.finish()?;
        let conn = Connection::open(&path)?;
        conn.execute(
            "ATTACH DATABASE ?1 AS legacy",
            [legacy.to_string_lossy().as_ref()],
        )?;
        for table in [
            "a_records",
            "b_records",
            "relationships",
            "field_scores",
            "metadata",
        ] {
            for (a, b) in [("main", "legacy"), ("legacy", "main")] {
                let count: i64 = conn.query_row(&format!("SELECT count(*) FROM (SELECT * FROM {a}.{table} EXCEPT SELECT * FROM {b}.{table})"), [], |r| r.get(0))?;
                assert_eq!(count, 0, "streaming must preserve {table}");
            }
        }
        let original = std::fs::read(&path)?;
        let mut duplicate = SqliteBatchSink::new(path.clone(), manifest(), false);
        duplicate.begin(&duplicate.subscriptions())?;
        duplicate.abort()?;
        assert_eq!(
            std::fs::read(&path)?,
            original,
            "abort preserves existing output"
        );
        let mut replacement = SqliteBatchSink::new(path.clone(), manifest(), false);
        replacement.begin(&replacement.subscriptions())?;
        replacement.finish()?;
        let replaced = Connection::open(&path)?;
        let count: i64 =
            replaced.query_row("SELECT count(*) FROM relationships", [], |r| r.get(0))?;
        assert_eq!(count, 0, "successful rerun replaces stale output");
        let abort_path = dir.path().join("abort.db");
        let mut abort = SqliteBatchSink::new(abort_path.clone(), manifest(), false);
        abort.begin(&abort.subscriptions())?;
        abort.abort()?;
        assert!(!abort_path.exists(), "abort must not publish");

        let evidence_path = dir.path().join("evidence.db");
        let mut evidence = SqliteBatchSink::new(evidence_path.clone(), manifest(), true);
        evidence.begin(&evidence.subscriptions())?;
        evidence.write_batch(BatchRows::Relationships(&rows))?;
        evidence.write_batch(BatchRows::CandidateEdges(&[
            crate::batch::io::CandidateEdgeRow {
                a_id: "one".into(),
                b_id: "one".into(),
                rank: 1,
                score: 0.95,
            },
            crate::batch::io::CandidateEdgeRow {
                a_id: "loser".into(),
                b_id: "one".into(),
                rank: 300,
                score: 0.8,
            },
        ]))?;
        evidence.write_batch(BatchRows::FieldScores(&[crate::batch::io::FieldScoreRow {
            a_id: "loser".into(),
            b_id: "one".into(),
            field_a: "name".into(),
            field_b: "name".into(),
            method: "exact".into(),
            score: 0.8,
            weight: 1.0,
        }]))?;
        evidence.finish()?;
        let conn = Connection::open(evidence_path)?;
        let selected: String = conn.query_row(
            "SELECT relationship_type FROM relationships WHERE a_id='one'",
            [],
            |r| r.get(0),
        )?;
        assert_eq!(
            selected, "match",
            "evidence must not replace selected links"
        );
        let rank: i64 = conn.query_row(
            "SELECT rank FROM candidate_edges WHERE a_id='loser'",
            [],
            |r| r.get(0),
        )?;
        assert_eq!(rank, 300, "evidence rank must remain unsaturated");
        let copies: i64 = conn.query_row(
            "SELECT count(*) FROM relationships WHERE a_id='loser'",
            [],
            |r| r.get(0),
        )?;
        assert_eq!(
            copies, 0,
            "direct SQLite output keeps losing edges only in evidence"
        );
        assert!(
            !conn.prepare("PRAGMA foreign_key_check")?.exists([])?,
            "losing field scores reference their candidate edge"
        );
        let count: i64 = conn.query_row("SELECT count(*) FROM field_scores", [], |r| r.get(0))?;
        assert_eq!(count, 1, "losing candidate field evidence must survive");
        Ok(())
    }

    #[test]
    fn output_db_preserves_distinct_payload_id_and_reserved_source_names()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        for source_id in ["id", "ID"] {
            let fields: Vec<String> = [
                "entity\"key",
                source_id,
                "__melder_source_id",
                "__MELDER_SOURCE_ID_",
                "quoted\"; DROP TABLE relationships; --",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect();
            let record: Record = fields
                .iter()
                .enumerate()
                .map(|(i, name)| (name.clone(), format!("payload-{i}")))
                .collect();
            let records = HashMap::from([("internal-key".into(), record.clone())]);
            let manifest = OutputManifest {
                mode: Mode::Match,
                job_name: "mapping".into(),
                a_id_field: fields[0].clone(),
                b_id_field: fields[0].clone(),
                a_fields: fields.clone(),
                b_fields: fields.clone(),
                auto_match: 0.9,
                review_floor: 0.7,
                min_score_gap: None,
                top_n: 5,
                model: String::new(),
            };
            let path = dir.path().join(format!("{source_id}.db"));
            build_db(&path, &records, &records, &[], &[], &manifest)?;
            let conn = Connection::open(path)?;
            for table in ["a_records", "b_records"] {
                let projections = fields
                    .iter()
                    .map(|field| record_column(field, &fields))
                    .collect::<Vec<_>>()
                    .join(", ");
                let actual = conn.query_row(
                    &format!("SELECT id, {projections} FROM {table}"),
                    [],
                    |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            fields
                                .iter()
                                .enumerate()
                                .map(|(i, _)| row.get::<_, String>(i + 1))
                                .collect::<rusqlite::Result<Vec<_>>>()?,
                        ))
                    },
                )?;
                assert_eq!(actual.0, "internal-key", "output PK must stay internal");
                assert_eq!(
                    actual.1,
                    fields.iter().map(|f| record[f].clone()).collect::<Vec<_>>(),
                    "output payload must not be replaced by the internal key"
                );
                assert_ne!(
                    record_column_name(source_id, &fields),
                    "id",
                    "payload id must have a separate physical column"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn output_db_does_not_duplicate_id_when_it_is_the_configured_key() -> rusqlite::Result<()> {
        let conn = Connection::open_in_memory()?;
        let fields = vec!["id".to_owned(), "name".to_owned()];
        create_records_table(&conn, "a_records", "id", &fields)?;
        insert_records(
            &conn,
            "a_records",
            "id",
            &fields,
            &HashMap::from([(
                "key".into(),
                Record::from([("id".into(), "key".into()), ("name".into(), "Alice".into())]),
            )]),
        )?;
        let row: (String, String) = conn.query_row("SELECT * FROM a_records", [], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })?;
        assert_eq!(row, ("key".into(), "Alice".into()), "one key column only");
        Ok(())
    }
}
