//! Real legacy writer parity checks.
use super::*;
use crate::batch::io::{CandidateEdgeRow, RelationshipRow, UnmatchedRow};
use crate::output::build::{CandidateRow, Relationship};

struct Lookup;
impl Projection for Lookup {
    fn record(&mut self, _: Side, _: &str) -> Result<Option<Record>, String> {
        Ok(Some(Record::from([(
            "name".into(),
            "quoted,\nvalue".into(),
        )])))
    }
}
fn layout(directory: PathBuf) -> LegacyLayout {
    LegacyLayout {
        directory,
        a_fields: vec!["id".into(), "name".into()],
        b_fields: vec!["id".into(), "name".into()],
        a_id: "id".into(),
        b_id: "id".into(),
        evidence: true,
    }
}
#[test]
fn field_evidence_numeric_spelling_golden() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let mut sink = LegacyCsvSink::new(layout(dir.path().into()), Lookup);
    sink.begin(&sink.subscriptions())?;
    for (score, weight) in [(1.0, 0.0), (0.5, 1.0), (0.0000001, -0.0)] {
        sink.write_batch(BatchRows::FieldScores(&[crate::batch::io::FieldScoreRow {
            a_id: "a".into(),
            b_id: "b".into(),
            field_a: "name".into(),
            field_b: "name".into(),
            method: "exact".into(),
            score,
            weight,
        }]))?;
    }
    sink.finish()?;
    assert_eq!(
        std::fs::read_to_string(dir.path().join("field_scores.csv"))?,
        "a_id,b_id,field_a,field_b,method,score,weight\na,b,name,name,exact,1.0,0.0\na,b,name,name,exact,0.5,1.0\na,b,name,name,exact,1e-7,-0.0\n",
        "frozen shortlist serializer spelling must survive"
    );
    Ok(())
}

#[test]
fn csv_replacement_is_deferred_until_finish() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let destination = dir.path().join("relationships.csv");
    std::fs::write(&destination, "previous output")?;
    let mut sink = LegacyCsvSink::new(layout(dir.path().into()), Lookup);
    sink.begin(&sink.subscriptions())?;
    sink.abort()?;
    assert_eq!(
        std::fs::read_to_string(&destination)?,
        "previous output",
        "abort preserves existing output"
    );
    sink.begin(&sink.subscriptions())?;
    sink.finish()?;
    assert_ne!(
        std::fs::read_to_string(&destination)?,
        "previous output",
        "successful rerun replaces output"
    );
    Ok(())
}

#[test]
fn csv_matches_legacy_bytes() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let mut sink = LegacyCsvSink::new(layout(dir.path().join("stream")), Lookup);
    sink.begin(&sink.subscriptions())?;
    let r = RelationshipRow {
        a_id: "a".into(),
        b_id: "b".into(),
        score: Some(0.123456789),
        rank: Some(2),
        relationship_type: "match".into(),
        reason: None,
    };
    sink.write_batch(BatchRows::Relationships(&[r.clone()]))?;
    sink.write_batch(BatchRows::CandidateEdges(&[
        CandidateEdgeRow {
            a_id: "a".into(),
            b_id: "b".into(),
            rank: 1,
            score: 0.8,
        },
        CandidateEdgeRow {
            a_id: "a".into(),
            b_id: "b".into(),
            rank: 300,
            score: 0.7,
        },
    ]))?;
    sink.write_batch(BatchRows::Unmatched(&[UnmatchedRow {
        side: Side::B,
        id: "b".into(),
        best_id: Some("a".into()),
        best_score: Some(0.123456789),
    }]))?;
    sink.finish()?;
    let rec = Lookup.record(Side::A, "a")?.ok_or("record")?;
    crate::output::csv::write_relationships_csv(
        &dir.path().join("relationships.csv"),
        &[Relationship {
            a_id: r.a_id,
            b_id: r.b_id,
            score: r.score,
            rank: r.rank,
            relationship_type: r.relationship_type,
            reason: r.reason,
        }],
        &std::collections::HashMap::from([("a".into(), rec.clone())]),
        &["id".into(), "name".into()],
        "id",
        "id",
    )?;
    crate::output::csv::write_candidates_csv(
        &dir.path().join("candidates.csv"),
        &[CandidateRow {
            a_id: "a".into(),
            b_id: "b".into(),
            rank: 255,
            score: 0.7,
        }],
        "id",
        "id",
    )?;
    crate::output::csv::write_unmatched_csv(
        &dir.path().join("unmatched.csv"),
        &[("b".into(), rec, Some(0.123456789), Some("a".into()))],
        &["id".into(), "name".into()],
        "id",
    )?;
    for name in ["relationships.csv", "candidates.csv", "unmatched.csv"] {
        assert_eq!(
            std::fs::read(dir.path().join(name))?,
            std::fs::read(dir.path().join("stream").join(name))?,
            "legacy byte parity: {name}"
        );
    }
    Ok(())
}

#[test]
fn sqlite_greedy_matches_legacy_bytes() -> Result<(), Box<dyn std::error::Error>> {
    use crate::models::{Classification, MatchResult};
    let config = crate::config::load_config(std::path::Path::new(
        "benchmarks/batch/10kx10k_flat/cold/config.yaml",
    ))?;
    let dir = tempfile::tempdir()?;
    let mut sink = LegacyCsvSink::sqlite_greedy(layout(dir.path().join("stream")), Lookup, &config);
    sink.begin(&sink.subscriptions())?;
    sink.write_batch(BatchRows::Relationships(&[RelationshipRow {
        a_id: "a".into(),
        b_id: "b".into(),
        score: Some(0.123456789),
        rank: Some(1),
        relationship_type: "match".into(),
        reason: None,
    }]))?;
    sink.write_batch(BatchRows::Relationships(&[RelationshipRow {
        a_id: "protected".into(),
        b_id: "protected".into(),
        score: None,
        rank: None,
        relationship_type: "match".into(),
        reason: None,
    }]))?;
    sink.finish()?;
    crate::batch::write_results_csv(
        &dir.path().join("relationships.csv"),
        &[MatchResult {
            query_id: "b".into(),
            matched_id: "a".into(),
            query_side: Side::B,
            score: 0.123456789,
            field_scores: vec![],
            classification: Classification::Auto,
            matched_record: None,
            from_crossmap: false,
            rank: Some(1),
            reason: None,
        }],
        &config,
    )?;
    crate::batch::write_unmatched_csv(&dir.path().join("unmatched.csv"), &[], "id")?;
    for name in ["relationships.csv", "unmatched.csv"] {
        assert_eq!(
            std::fs::read(dir.path().join(name))?,
            std::fs::read(dir.path().join("stream").join(name))?,
            "SQLite greedy byte parity: {name}"
        );
    }
    Ok(())
}

#[cfg(feature = "parquet-format")]
#[test]
fn parquet_matches_legacy_batches() -> Result<(), Box<dyn std::error::Error>> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let dir = tempfile::tempdir()?;
    let mut sink =
        crate::output::parquet::LegacyParquetSink::new(layout(dir.path().join("stream")), Lookup);
    sink.begin(&sink.subscriptions())?;
    sink.write_batch(BatchRows::CandidateEdges(&[CandidateEdgeRow {
        a_id: "a".into(),
        b_id: "b".into(),
        rank: 300,
        score: 0.123456789,
    }]))?;
    sink.finish()?;
    crate::output::parquet::write_candidates_parquet(
        &dir.path().join("baseline.parquet"),
        &[CandidateRow {
            a_id: "a".into(),
            b_id: "b".into(),
            rank: 255,
            score: 0.123456789,
        }],
        "id",
        "id",
    )?;
    let read = |path| -> Result<Vec<arrow::record_batch::RecordBatch>, Box<dyn std::error::Error>> {
        Ok(ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?
            .build()?
            .collect::<Result<Vec<_>, _>>()?)
    };
    assert_eq!(
        read(dir.path().join("baseline.parquet"))?,
        read(dir.path().join("stream/candidates.parquet"))?,
        "typed Parquet legacy parity"
    );
    Ok(())
}
