//! Streaming legacy file projections with caller-owned bounded record lookup.

use std::fs::File;
use std::path::PathBuf;

use crate::batch::io::{BatchRows, BatchSink, Dataset};
use crate::models::{Record, Side};

/// Auxiliary access owned by the caller; implementations must not rescore pairs.
pub trait Projection {
    /// Fetch only the requested record (missing records project as null fields).
    fn record(&mut self, side: Side, id: &str) -> Result<Option<Record>, String>;
    /// Exact retained field evidence for SQLite greedy CSV (never rescore).
    fn field_score(
        &mut self,
        _a: &str,
        _b: &str,
        _field_a: &str,
        _field_b: &str,
    ) -> Result<Option<f64>, String> {
        Ok(None)
    }
}

/// Legacy mapped-column bundle. Evidence files are explicitly enabled.
pub struct LegacyLayout {
    pub directory: PathBuf,
    pub a_fields: Vec<String>,
    pub b_fields: Vec<String>,
    pub a_id: String,
    pub b_id: String,
    pub evidence: bool,
}

pub(crate) enum Cell {
    Text(String),
    Float(f64),
    Rank(u8),
    Null,
}

impl LegacyLayout {
    pub(crate) fn datasets(&self) -> Vec<Dataset> {
        let mut result = vec![Dataset::Relationships, Dataset::Unmatched];
        if self.evidence {
            result.extend([Dataset::CandidateEdges, Dataset::FieldScores]);
        }
        result
    }
    pub(crate) fn columns(&self, d: Dataset) -> Vec<String> {
        match d {
            Dataset::Relationships => {
                super::super::columns::relationships(&self.a_fields, &self.a_id, &self.b_id)
            }
            Dataset::Unmatched => super::super::columns::unmatched(&self.b_fields, &self.b_id),
            Dataset::CandidateEdges => super::super::columns::candidates(&self.b_id, &self.a_id),
            Dataset::FieldScores => [
                "a_id", "b_id", "field_a", "field_b", "method", "score", "weight",
            ]
            .map(str::to_owned)
            .to_vec(),
        }
    }
    pub(crate) fn project(
        &self,
        rows: BatchRows<'_>,
        lookup: &mut dyn Projection,
        mut emit: impl FnMut(Vec<Cell>) -> Result<(), String>,
    ) -> Result<(), String> {
        use Cell::{Float as F, Null as N, Rank as R, Text as T};
        let number = |n: Option<f64>| n.map(F).unwrap_or(N);
        let text = |s: &Option<String>| s.clone().map(T).unwrap_or(N);
        let fields = |row: &mut Vec<Cell>, record: Option<Record>, fields: &[String], id: &str| {
            for f in fields.iter().filter(|f| f.as_str() != id) {
                row.push(
                    record
                        .as_ref()
                        .and_then(|r| r.get(f))
                        .cloned()
                        .map(T)
                        .unwrap_or(N),
                );
            }
        };
        match rows {
            BatchRows::Relationships(rows) => {
                for r in rows {
                    if !matches!(
                        r.relationship_type.as_str(),
                        "match" | "review" | "enroll_edge"
                    ) {
                        continue;
                    }
                    let mut row = vec![
                        T(r.b_id.clone()),
                        T(r.a_id.clone()),
                        number(r.score),
                        T(r.relationship_type.clone()),
                        text(&r.reason),
                        r.rank.map(R).unwrap_or(N),
                    ];
                    fields(
                        &mut row,
                        lookup.record(Side::A, &r.a_id)?,
                        &self.a_fields,
                        &self.a_id,
                    );
                    emit(row)?;
                }
            }
            BatchRows::Unmatched(rows) => {
                for r in rows.iter().filter(|r| r.side == Side::B) {
                    let mut row = vec![T(r.id.clone())];
                    fields(
                        &mut row,
                        lookup.record(Side::B, &r.id)?,
                        &self.b_fields,
                        &self.b_id,
                    );
                    row.extend([number(r.best_score), text(&r.best_id)]);
                    emit(row)?;
                }
            }
            BatchRows::CandidateEdges(rows) => {
                for r in rows.iter().filter(|r| r.rank >= 2) {
                    emit(vec![
                        T(r.b_id.clone()),
                        R(r.rank.min(255) as u8),
                        T(r.a_id.clone()),
                        F(r.score),
                    ])?;
                }
            }
            BatchRows::FieldScores(rows) => {
                for r in rows {
                    emit(vec![
                        T(r.a_id.clone()),
                        T(r.b_id.clone()),
                        T(r.field_a.clone()),
                        T(r.field_b.clone()),
                        T(r.method.clone()),
                        F(r.score),
                        F(r.weight),
                    ])?;
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn stem(d: Dataset) -> &'static str {
    match d {
        Dataset::Relationships => "relationships",
        Dataset::Unmatched => "unmatched",
        Dataset::CandidateEdges => "candidates",
        Dataset::FieldScores => "field_scores",
    }
}

/// Legacy CSV bundle staged incrementally, then published with replacement.
pub struct LegacyCsvSink<P: Projection> {
    layout: LegacyLayout,
    projection: P,
    greedy: Option<Vec<(String, String)>>,
    unmatched_header: bool,
    writers: Vec<(Dataset, PathBuf, PathBuf, csv::Writer<File>)>,
}
impl<P: Projection> LegacyCsvSink<P> {
    /// Bind legacy schema and bounded auxiliary record access.
    pub fn new(layout: LegacyLayout, projection: P) -> Self {
        Self {
            layout,
            projection,
            greedy: None,
            unmatched_header: false,
            writers: Vec::new(),
        }
    }
    /// SQLite greedy CSV layout. `b_fields` must be the sorted union of fields
    /// among unmatched records, not the input schema. BM25 keys are normalized.
    pub fn sqlite_greedy(
        layout: LegacyLayout,
        projection: P,
        config: &crate::config::Config,
    ) -> Self {
        let mut sink = Self::new(layout, projection);
        sink.greedy = Some(
            config
                .match_fields
                .iter()
                .map(|f| {
                    if f.method == crate::config::MatchMethod::Bm25 {
                        ("bm25".into(), "bm25".into())
                    } else {
                        (f.field_a.clone(), f.field_b.clone())
                    }
                })
                .collect(),
        );
        sink
    }
}
impl<P: Projection> BatchSink for LegacyCsvSink<P> {
    fn name(&self) -> &str {
        "legacy-csv"
    }
    fn subscriptions(&self) -> Vec<Dataset> {
        self.layout.datasets()
    }
    fn begin(&mut self, datasets: &[Dataset]) -> Result<(), String> {
        std::fs::create_dir_all(&self.layout.directory).map_err(|e| e.to_string())?;
        for &d in datasets {
            let dest = self.layout.directory.join(format!("{}.csv", stem(d)));
            let tmp = dest.with_extension("csv.tmp");
            let file = File::options()
                .write(true)
                .create_new(true)
                .open(&tmp)
                .map_err(|e| e.to_string())?;
            self.writers
                .push((d, tmp, dest, csv::Writer::from_writer(file)));
            let header = if let Some(fields) = &self.greedy {
                match d {
                    Dataset::Relationships => {
                        let mut h = vec![
                            "a_id".into(),
                            "b_id".into(),
                            "score".into(),
                            "classification".into(),
                        ];
                        h.extend(fields.iter().map(|(a, b)| format!("{a}_{b}_score")));
                        h
                    }
                    Dataset::Unmatched => continue,
                    _ => self.layout.columns(d),
                }
            } else {
                self.layout.columns(d)
            };
            self.writers
                .last_mut()
                .expect("inserted writer")
                .3
                .write_record(header)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
    fn write_batch(&mut self, rows: BatchRows<'_>) -> Result<(), String> {
        let d = rows.dataset();
        let w = &mut self
            .writers
            .iter_mut()
            .find(|w| w.0 == d)
            .ok_or("dataset not begun")?
            .3;
        if let BatchRows::FieldScores(rows) = rows {
            for r in rows {
                w.serialize((
                    &r.a_id, &r.b_id, &r.field_a, &r.field_b, &r.method, r.score, r.weight,
                ))
                .map_err(|e| e.to_string())?;
            }
            return Ok(());
        }
        if let Some(fields) = &self.greedy {
            match rows {
                BatchRows::Relationships(rows) => {
                    for r in rows.iter().filter(|r| {
                        matches!(r.relationship_type.as_str(), "match" | "review")
                            && r.score.is_some()
                    }) {
                        let mut row = vec![
                            r.a_id.clone(),
                            r.b_id.clone(),
                            format!("{:.4}", r.score.unwrap_or(0.0)),
                            if r.relationship_type == "match" {
                                "auto".into()
                            } else {
                                "review".into()
                            },
                        ];
                        for (a, b) in fields {
                            row.push(format!(
                                "{:.4}",
                                self.projection
                                    .field_score(&r.a_id, &r.b_id, a, b)?
                                    .unwrap_or(0.0)
                            ));
                        }
                        w.write_record(row).map_err(|e| e.to_string())?;
                    }
                    return Ok(());
                }
                BatchRows::Unmatched(rows) => {
                    for r in rows.iter().filter(|r| r.side == Side::B) {
                        let mut header = vec![self.layout.b_id.clone(), "score".into()];
                        header.extend(
                            self.layout
                                .b_fields
                                .iter()
                                .filter(|f| *f != &self.layout.b_id)
                                .cloned(),
                        );
                        if !self.unmatched_header {
                            w.write_record(&header).map_err(|e| e.to_string())?;
                            self.unmatched_header = true;
                        }
                        let record = self.projection.record(Side::B, &r.id)?.unwrap_or_default();
                        let row = header
                            .iter()
                            .map(|f| {
                                if f == &self.layout.b_id {
                                    r.id.clone()
                                } else if f == "score" {
                                    r.best_score.map(|n| format!("{n:.4}")).unwrap_or_default()
                                } else {
                                    record.get(f).cloned().unwrap_or_default()
                                }
                            })
                            .collect::<Vec<_>>();
                        w.write_record(row).map_err(|e| e.to_string())?;
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
        self.layout.project(rows, &mut self.projection, |row| {
            w.write_record(row.into_iter().map(|c| match c {
                Cell::Text(s) => s,
                Cell::Float(n) if d == Dataset::FieldScores => n.to_string(),
                Cell::Float(n) => format!("{n:.4}"),
                Cell::Rank(n) => n.to_string(),
                Cell::Null => String::new(),
            }))
            .map_err(|e| e.to_string())
        })
    }
    fn finish(&mut self) -> Result<(), String> {
        for (d, tmp, dest, w) in &mut self.writers {
            if self.greedy.is_some() && *d == Dataset::Unmatched && !self.unmatched_header {
                w.write_record([self.layout.b_id.as_str(), "score"])
                    .map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| e.to_string())?;
            std::fs::rename(&*tmp, dest).map_err(|e| e.to_string())?;
        }
        self.writers.clear();
        Ok(())
    }
    fn abort(&mut self) -> Result<(), String> {
        let mut error = None;
        for (_, tmp, _, w) in self.writers.drain(..) {
            drop(w);
            if let Err(e) = std::fs::remove_file(tmp)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                error = Some(e.to_string());
            }
        }
        error.map_or(Ok(()), Err)
    }
}
#[cfg(test)]
#[path = "parity_tests.rs"]
mod tests;

impl<P: Projection> Drop for LegacyCsvSink<P> {
    fn drop(&mut self) {
        let _ = self.abort();
    }
}
