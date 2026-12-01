//! VectorDB abstraction layer.
//!
//! Defines a backend-agnostic trait for vector storage and search.
//! Implementations:
//! - `FlatVectorDB`: wraps the existing brute-force `VecIndex` (O(N) search)
//! - `UsearchVectorDB`: per-block HNSW indices via usearch (O(log N) search)
//!
//! The rest of melder interacts only with the `VectorDB` trait.
//! Implementations handle their own persistence format, key mapping,
//! block routing, and concurrency internally.

pub mod common;
pub mod flat;
pub mod manifest;
pub mod texthash;
#[cfg(feature = "usearch")]
pub mod usearch_backend;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::collections::HashSet;
use std::fmt::Debug;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use manifest::{
    StaleReason, blocking_hash, check_manifest, file_fingerprint, make_manifest, read_manifest,
    write_manifest,
};
use texthash::compute_text_hash;

use tracing::{info, warn};

use crate::config::Config;
use crate::config::schema::{BlockingConfig, MatchMethod};
use crate::encoder::Encoder;
use crate::error::MelderError;
use crate::models::{Record, Side};

/// Errors from vector database operations.
#[derive(Debug, thiserror::Error)]
pub enum VectorDBError {
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("backend error: {0}")]
    Backend(String),

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("config mismatch: {0}")]
    ConfigMismatch(String),
}

/// Search result: (id, score) pair.
#[must_use]
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub id: String,
    pub score: f32,
}

/// Backend-agnostic vector storage and search.
///
/// All implementations must be `Send + Sync` for use in concurrent
/// server contexts. Implementations handle their own internal locking.
///
/// Vectors are assumed to be L2-normalized. Search returns results
/// ranked by dot product (= cosine similarity for normalized vectors),
/// highest first.
///
/// Methods that accept `record` and `side` allow block-aware backends
/// (e.g. `UsearchVectorDB`) to compute block keys from the record's
/// fields. Flat backends ignore these parameters.
pub trait VectorDB: Send + Sync + Debug {
    /// Insert or replace a vector for the given ID.
    ///
    /// If the ID already exists, the vector is overwritten.
    /// Returns an error if `vec.len() != self.dim()`.
    ///
    /// `record` and `side` are used by block-aware backends to determine
    /// which block this vector belongs to. Flat backends ignore them.
    fn upsert(
        &self,
        id: &str,
        vec: &[f32],
        record: &Record,
        side: Side,
    ) -> Result<(), VectorDBError>;

    /// Remove a vector by ID.
    ///
    /// Returns `true` if the ID was found and removed, `false` if not found.
    /// Implementations may retain the vector internally for reuse (orphan
    /// retention) — the caller should not assume the vector is freed.
    fn remove(&self, id: &str) -> Result<bool, VectorDBError>;

    /// Find the top-K nearest vectors by dot product.
    ///
    /// Returns results sorted by score descending. If the index contains
    /// fewer than `k` vectors, returns all of them.
    ///
    /// `record` and `side` are used by block-aware backends to determine
    /// which block to search. Flat backends ignore them.
    fn search(
        &self,
        query: &[f32],
        k: usize,
        record: &Record,
        side: Side,
    ) -> Result<Vec<SearchResult>, VectorDBError>;

    /// Find the top-K nearest vectors, considering only IDs in `allowed`.
    ///
    /// This is the primary search method used during the scoring pipeline,
    /// where blocking pre-filters the candidate set.
    ///
    /// `record` and `side` are used by block-aware backends to determine
    /// which block to search. Flat backends ignore them.
    fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        allowed: &HashSet<String>,
        record: &Record,
        side: Side,
    ) -> Result<Vec<SearchResult>, VectorDBError>;

    /// Retrieve the vector for a given ID.
    ///
    /// Returns `None` if the ID is not present (or has been removed).
    fn get(&self, id: &str) -> Result<Option<Vec<f32>>, VectorDBError>;

    /// Check whether an ID exists in the index.
    fn contains(&self, id: &str) -> bool;

    /// Number of active vectors (excludes orphans/tombstones).
    fn len(&self) -> usize;

    /// Whether the index is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Embedding dimension.
    fn dim(&self) -> usize;

    /// Persist the index to disk.
    ///
    /// The format is implementation-specific. The path should be treated
    /// as a base path — implementations may create sidecar files
    /// (e.g. `path.keys` alongside `path`) or directory structures.
    fn save(&self, path: &Path) -> Result<(), VectorDBError>;

    /// Check whether a saved index at `path` is stale relative to the
    /// expected record count. Returns `true` if the index should be rebuilt.
    fn is_stale(path: &Path, expected_count: usize) -> Result<bool, VectorDBError>
    where
        Self: Sized;

    /// Return a snapshot of all stored text hashes.
    ///
    /// Used by `build_or_load_combined_index` to diff against current records
    /// and determine which ones need re-encoding. Returns an empty map if the
    /// backend was created without emb_specs (e.g. in tests).
    fn stored_text_hashes(&self) -> HashMap<String, u64>;

    /// Look up the stored text hash for a single record.
    ///
    /// Returns `None` if the ID has no stored hash (new record or backend
    /// created without emb_specs). Used by the live-mode encoding-skip
    /// optimisation to avoid re-encoding records whose embedding fields
    /// have not changed.
    fn text_hash_for(&self, id: &str) -> Option<u64>;
}

// ---------------------------------------------------------------------------
// Backend dispatch: factory functions that select flat vs usearch at runtime
// ---------------------------------------------------------------------------

/// Create a new empty vector index for the given backend.
///
/// - `blocking_config` is only used by the usearch backend (for per-block
///   routing). The flat backend ignores it.
/// - `emb_specs` are stored inside the index's `TextHashStore` so that
///   subsequent upserts can record text hashes for incremental re-encoding.
pub fn new_index(
    backend: &str,
    dim: usize,
    #[allow(unused_variables)] blocking_config: Option<&BlockingConfig>,
    emb_specs: &[(String, String, f64)],
    #[allow(unused_variables)] quantization: &str,
    #[allow(unused_variables)] expansion_search: usize,
) -> Box<dyn VectorDB> {
    match backend {
        #[cfg(feature = "usearch")]
        "usearch" => Box::new(usearch_backend::UsearchVectorDB::new_with_emb_specs(
            dim,
            blocking_config,
            emb_specs.to_vec(),
            quantization,
            expansion_search,
        )),
        _ => Box::new(flat::FlatVectorDB::new_with_emb_specs(
            dim,
            emb_specs.to_vec(),
        )),
    }
}

/// Load a vector index from a cache file.
///
/// `vector_index_mode` controls whether the usearch backend loads the index
/// fully into memory (`"load"`, default) or memory-maps it (`"mmap"`).
/// `expansion_search` sets the HNSW search beam width (0 = usearch default).
/// The flat backend ignores these parameters.
pub fn load_index(
    backend: &str,
    path: &Path,
    #[allow(unused_variables)] quantization: &str,
    #[allow(unused_variables)] vector_index_mode: &str,
    #[allow(unused_variables)] expansion_search: usize,
) -> Result<Box<dyn VectorDB>, VectorDBError> {
    match backend {
        #[cfg(feature = "usearch")]
        "usearch" => Ok(Box::new(usearch_backend::UsearchVectorDB::load(
            path,
            quantization,
            vector_index_mode,
            expansion_search,
        )?)),
        _ => Ok(Box::new(flat::FlatVectorDB::load(path)?)),
    }
}

/// Check whether a cached index is stale (needs rebuilding).
pub fn is_index_stale(
    backend: &str,
    path: &Path,
    expected_count: usize,
) -> Result<bool, VectorDBError> {
    match backend {
        #[cfg(feature = "usearch")]
        "usearch" => usearch_backend::UsearchVectorDB::is_stale(path, expected_count),
        _ => flat::FlatVectorDB::is_stale(path, expected_count),
    }
}

// ---------------------------------------------------------------------------
// Combined embedding index
// ---------------------------------------------------------------------------

/// Compute an 8-character FNV-1a hex hash of the embedding field spec string
/// and vector quantization setting.
///
/// The input is the ordered, semicolon-separated list of
/// `"field_a/field_b/weight"` tuples for all embedding match fields, plus
/// `";q=<quantization>"` suffix. Any change to field identity, order, weight,
/// or quantization produces a different hash, making the old cache path
/// unreachable and forcing a cold rebuild.
pub fn spec_hash(emb_specs: &[(String, String, f64)], vector_quantization: &str) -> String {
    let mut s: String = emb_specs
        .iter()
        .map(|(fa, fb, w)| format!("{}/{}/{:.6}", fa, fb, w))
        .collect::<Vec<_>>()
        .join(";");
    // Append quantization so that changing f32→f16 invalidates the cache.
    // "f32" is the default; we always include it for consistency.
    s.push_str(";q=");
    s.push_str(vector_quantization);
    crate::util::fnv1a_8(&s)
}

/// Adapt singular enrollment fields to the shared VectorDB backend API.
/// Backends store paired embedding tuples for side-aware text hashing/upserts;
/// this conversion is required by that API, not by enrollment's blocking cache hash.
pub(crate) fn enroll_embedding_field_specs(
    config: &crate::config::enroll_schema::EnrollJobConfig,
) -> Vec<(String, String, f64)> {
    config
        .match_fields
        .iter()
        .filter(|f| f.method == crate::config::schema::MatchMethod::Embedding)
        .map(|f| (f.field.clone(), f.field.clone(), f.weight))
        .collect()
}

/// Adapt singular fields for the shared usearch backend's block-routing API.
/// This is not used to compute enrollment cache identity.
pub(crate) fn enroll_backend_blocking_config(
    config: &crate::config::enroll_schema::EnrollBlockingConfig,
) -> BlockingConfig {
    BlockingConfig {
        enabled: config.enabled,
        operator: config.operator.clone(),
        fields: config
            .fields
            .iter()
            .map(|field| crate::config::schema::BlockingFieldPair {
                field_a: field.field.clone(),
                field_b: field.field.clone(),
            })
            .collect(),
        field_a: None,
        field_b: None,
    }
}

/// Return `(field_a, field_b, weight)` for embedding fields in config order.
pub fn embedding_field_specs(config: &Config) -> Vec<(String, String, f64)> {
    config
        .match_fields
        .iter()
        .filter(|mf| mf.method == MatchMethod::Embedding)
        .map(|mf| (mf.field_a.clone(), mf.field_b.clone(), mf.weight))
        .collect()
}

/// Derive the cache path for the combined embedding index.
///
/// Pattern: `{cache_dir}/{side_prefix}.combined_embedding_{hash}.index`
///
/// Example: `bench/cache/a.combined_embedding_a3f7c2b1.index`
pub fn combined_cache_path(cache_dir: &str, side_prefix: &str, hash: &str) -> PathBuf {
    Path::new(cache_dir).join(format!("{}.combined_embedding_{}.index", side_prefix, hash))
}

/// Encode a record's embedding fields into a single combined vector.
///
/// For each embedding field (in config order):
///   1. Extract the field value (empty string if field is missing).
///   2. Encode → 384-dim L2-normalised unit vector.
///   3. Scale every component by √weight.
///   4. Append to the output buffer.
///
/// Returns a vector of dimension `encoder_dim × N_embedding_fields`.
/// Returns an empty `Vec` if `emb_specs` is empty.
///
/// Mathematical property: for two records A and B with unit per-field vecs,
///   `dot(combined_A, combined_B) = Σᵢ wᵢ · cosine_sim(aᵢ, bᵢ)`
/// which equals the raw weighted embedding contribution used by `score_pair`.
pub fn encode_combined_vector(
    record: &Record,
    emb_specs: &[(String, String, f64)],
    encoder: &dyn Encoder,
    is_a_side: bool,
) -> Result<Vec<f32>, MelderError> {
    if emb_specs.is_empty() {
        return Ok(Vec::new());
    }

    let field_dim = encoder.dim();
    let mut combined = Vec::with_capacity(field_dim * emb_specs.len());

    for (field_a, field_b, weight) in emb_specs {
        let field_name = if is_a_side { field_a } else { field_b };
        let text = record
            .get(field_name)
            .map(|v| v.trim().to_string())
            .unwrap_or_default();

        let mut unit_vec = encoder.encode_one(&text).map_err(MelderError::Encoder)?;

        // Scale by √weight so dot products equal the weighted cosine sum.
        let sqrt_w = weight.sqrt() as f32;
        for v in &mut unit_vec {
            *v *= sqrt_w;
        }

        combined.extend_from_slice(&unit_vec);
    }

    Ok(combined)
}

/// Build or load the single combined embedding index for one side.
///
/// Cache path: `{cache_dir}/{side_prefix}.combined_embedding_{hash}.index`
/// Index dimension: `encoder_pool.dim() × N_embedding_fields`
///
/// Returns `None` if there are no embedding fields in config.
///
/// ## Cache decision logic (7 steps)
///
/// 1. **Manifest check** — any config mismatch → cold build with a log message.
/// 2. **Load** — load vectors + TextHashStore; failure → warn → cold build.
/// 3. **Diff** — FNV-hash each record's text; compare to stored hashes.
/// 4. **Full hit** — nothing to do → update manifest, return loaded index.
/// 5. **Threshold** — >90% of records changed → cold build is more efficient.
/// 6. **Incremental** — encode + upsert changed records, remove deleted ones.
/// 7. **Cold build** — encode everything from scratch.
///
/// When `skip_deletes` is true (live mode), records present in the cache but
/// absent from the dataset are retained rather than removed.  This preserves
/// vectors that were added via the API and persisted at shutdown — the WAL
/// replay will confirm their presence.  Batch and tune modes pass `false` so
/// stale records are cleaned up normally.
#[allow(clippy::too_many_arguments)]
pub fn build_or_load_combined_index(
    backend: &str,
    cache_dir: Option<&str>,
    records: &HashMap<String, Record>,
    ids: &[String],
    config: &Config,
    is_a_side: bool,
    encoder: &dyn Encoder,
    skip_deletes: bool,
    source_path: Option<&Path>,
) -> Result<Option<Box<dyn VectorDB>>, MelderError> {
    build_or_load_combined_index_resources(
        backend,
        cache_dir,
        records,
        ids,
        &embedding_field_specs(config),
        blocking_hash(&config.blocking),
        config.blocking.enabled.then_some(&config.blocking),
        &config.performance,
        &config.embeddings.model,
        is_a_side,
        encoder,
        skip_deletes,
        source_path,
    )
}

pub(crate) trait IndexRecords: Sync {
    fn record(&self, id: &str) -> Result<std::borrow::Cow<'_, Record>, MelderError>;
}
impl IndexRecords for HashMap<String, Record> {
    fn record(&self, id: &str) -> Result<std::borrow::Cow<'_, Record>, MelderError> {
        self.get(id)
            .map(std::borrow::Cow::Borrowed)
            .ok_or_else(|| MelderError::Other(anyhow::anyhow!("missing index record: {id}")))
    }
}
struct StoreRecords<'a>(&'a dyn crate::store::RecordStore, Side);
impl IndexRecords for StoreRecords<'_> {
    fn record(&self, id: &str) -> Result<std::borrow::Cow<'_, Record>, MelderError> {
        self.0
            .get(self.1, id)
            .map_err(|e| MelderError::Other(anyhow::anyhow!(e)))?
            .map(std::borrow::Cow::Owned)
            .ok_or_else(|| MelderError::Other(anyhow::anyhow!("missing index record: {id}")))
    }
}
/// Prepare an embedding index using bounded reads from the authoritative store.
/// `source_path` must identify the actual ingested data file, never a connector
/// configuration or executable. Pass `None` for native sources so cache reuse
/// checks record text hashes even when record counts have not changed.
#[allow(clippy::too_many_arguments)]
pub fn build_or_load_store_index(
    backend: &str,
    cache_dir: Option<&str>,
    store: &dyn crate::store::RecordStore,
    ids: &[String],
    config: &Config,
    is_a_side: bool,
    encoder: &dyn Encoder,
    source_path: Option<&Path>,
) -> Result<Option<Box<dyn VectorDB>>, MelderError> {
    build_or_load_combined_index_resources(
        backend,
        cache_dir,
        &StoreRecords(store, if is_a_side { Side::A } else { Side::B }),
        ids,
        &embedding_field_specs(config),
        blocking_hash(&config.blocking),
        config.blocking.enabled.then_some(&config.blocking),
        &config.performance,
        &config.embeddings.model,
        is_a_side,
        encoder,
        false,
        source_path,
    )
}

/// Build an index from resource settings without requiring a paired job.
/// Specs use the shared backend's paired field API; the caller supplies the
/// blocking hash for its native configuration shape. `blocking_config` is only
/// for actual backend block routing, never for manifest hashing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_or_load_combined_index_resources(
    backend: &str,
    cache_dir: Option<&str>,
    records: &dyn IndexRecords,
    ids: &[String],
    emb_specs: &[(String, String, f64)],
    current_blocking_hash: String,
    blocking_config: Option<&BlockingConfig>,
    performance: &crate::config::schema::PerformanceConfig,
    model: &str,
    is_a_side: bool,
    encoder: &dyn Encoder,
    skip_deletes: bool,
    source_path: Option<&Path>,
) -> Result<Option<Box<dyn VectorDB>>, MelderError> {
    if emb_specs.is_empty() {
        return Ok(None);
    }

    let side = if is_a_side { "A" } else { "B" };
    let side_prefix = if is_a_side { "a" } else { "b" };
    let side_enum = if is_a_side { Side::A } else { Side::B };
    let field_dim = encoder.dim();
    let combined_dim = field_dim * emb_specs.len();
    let vq = performance.vector_quantization.as_deref().unwrap_or("f32");
    let vim = performance.vector_index_mode.as_deref().unwrap_or("load");
    let es = performance.expansion_search.unwrap_or(0);
    let current_spec_hash = spec_hash(emb_specs, vq);
    let current_model = model;
    let current_fp = source_path.and_then(file_fingerprint);

    // -----------------------------------------------------------------------
    // Cache path
    // -----------------------------------------------------------------------
    let cache_path_opt: Option<PathBuf> =
        cache_dir.map(|dir| combined_cache_path(dir, side_prefix, &current_spec_hash));

    // -----------------------------------------------------------------------
    // Steps 1–6: attempt to use / incrementally update existing cache
    // -----------------------------------------------------------------------
    if let Some(ref cache_path) = cache_path_opt {
        // Step 1: Manifest check
        let stale_reason = check_manifest(
            cache_path,
            &current_spec_hash,
            &current_blocking_hash,
            current_model,
        );

        let proceed_to_load = match &stale_reason {
            StaleReason::Fresh | StaleReason::Missing => true,
            reason => {
                warn!(side = side, reason = %reason, "combined index cache invalidated, rebuilding");
                false
            }
        };

        // For flat backend the cache is a single `.index` file; for usearch
        // it is a `.usearchdb` directory next to the `.index` path.  Check
        // whichever is appropriate so we don't miss an existing usearch cache.
        let cache_exists = cache_path.exists() || cache_path.with_extension("usearchdb").is_dir();

        if proceed_to_load && cache_exists {
            // Step 2: Load existing index
            let load_start = Instant::now();
            match load_index(backend, cache_path, vq, vim, es) {
                Err(e) => {
                    warn!(side = side, error = %e, "combined index cache load failed, rebuilding");
                    // fall through to cold build
                }
                Ok(index) => {
                    // Fast path: if the source file hasn't changed at all,
                    // skip the O(N) text-hash diff entirely.
                    if let Some(ref manifest) = read_manifest(cache_path).ok().flatten()
                        && let (Some(stored_fp), Some(cur_fp)) =
                            (&manifest.source_fingerprint, &current_fp)
                        && stored_fp == cur_fp
                        && index.len() == ids.len()
                    {
                        let elapsed_ms = load_start.elapsed().as_secs_f64() * 1000.0;
                        info!(
                            side = side,
                            vecs = index.len(),
                            elapsed_ms = format!("{:.1}", elapsed_ms).as_str(),
                            "loaded combined index from cache, source unchanged"
                        );
                        return Ok(Some(index));
                    }

                    // Step 3: Diff — O(N) with no ONNX calls
                    let stored = index.stored_text_hashes();
                    let current_ids_set: HashSet<&str> = ids.iter().map(|s| s.as_str()).collect();

                    let mut to_encode = Vec::new();
                    for id in ids {
                        let record = records.record(id.as_str())?;
                        let current_hash = compute_text_hash(&record, emb_specs, side_enum);
                        if stored.get(id.as_str()) != Some(&current_hash) {
                            to_encode.push(id);
                        }
                    }

                    let to_delete: Vec<String> = if skip_deletes {
                        // Live mode: extra records in cache are WAL additions
                        // that will be confirmed during replay — do not remove.
                        vec![]
                    } else {
                        stored
                            .keys()
                            .filter(|id| !current_ids_set.contains(id.as_str()))
                            .cloned()
                            .collect()
                    };

                    // Step 4: Full cache hit
                    if to_encode.is_empty() && to_delete.is_empty() {
                        let elapsed_ms = load_start.elapsed().as_secs_f64() * 1000.0;
                        info!(
                            side = side,
                            vecs = index.len(),
                            elapsed_ms = format!("{:.1}", elapsed_ms).as_str(),
                            "loaded combined index from cache, all fresh"
                        );
                        // Refresh the manifest with the current record count.
                        let m = make_manifest(
                            current_spec_hash.clone(),
                            current_blocking_hash.clone(),
                            current_model.to_string(),
                            ids.len(),
                            current_fp.clone(),
                        );
                        if let Err(e) = write_manifest(cache_path, &m) {
                            warn!(side = side, error = %e, "could not update manifest");
                        }
                        return Ok(Some(index));
                    }

                    // Step 5: Threshold check — if >90% changed, cold build
                    // is cheaper (better batching, no incremental overhead).
                    let total_changes = to_encode.len() + to_delete.len();
                    let total = ids.len().max(1);
                    if total_changes * 10 > total * 9 {
                        info!(
                            side = side,
                            changed = total_changes,
                            total = total,
                            "cold rebuild more efficient"
                        );
                        // fall through to cold build
                    } else {
                        // Step 6: Incremental path
                        info!(
                            side = side,
                            new_records = to_encode.len(),
                            removed = to_delete.len(),
                            "updating embedding cache"
                        );
                        let incr_start = Instant::now();

                        // Remove deleted records first.
                        for id in &to_delete {
                            index
                                .remove(id)
                                .map_err(|e| MelderError::Other(anyhow::anyhow!("{}", e)))?;
                        }

                        // Encode and upsert changed records in batches.
                        encode_and_upsert(
                            &*index,
                            &to_encode,
                            records,
                            emb_specs,
                            encoder,
                            combined_dim,
                            is_a_side,
                            side_enum,
                            side,
                        )?;

                        let incr_elapsed = incr_start.elapsed();
                        info!(
                            side = side,
                            vecs = index.len(),
                            elapsed_s = format!("{:.1}", incr_elapsed.as_secs_f64()).as_str(),
                            "combined index updated"
                        );

                        // Save updated index + sidecars.
                        ensure_parent(cache_path);
                        if let Err(e) = index.save(cache_path) {
                            warn!(side = side, error = %e, "failed to save combined index cache");
                        } else {
                            let m = make_manifest(
                                current_spec_hash.clone(),
                                current_blocking_hash.clone(),
                                current_model.to_string(),
                                ids.len(),
                                current_fp.clone(),
                            );
                            if let Err(e) = write_manifest(cache_path, &m) {
                                warn!(side = side, error = %e, "could not write manifest");
                            }
                            info!(
                                side = side,
                                path = %cache_path.display(),
                                "saved combined index cache"
                            );
                        }

                        return Ok(Some(index));
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Step 7: Cold build
    // -----------------------------------------------------------------------
    info!(
        side = side,
        records = ids.len(),
        dim = combined_dim,
        fields = emb_specs.len(),
        "building combined embedding index"
    );
    let build_start = Instant::now();
    let index = new_index(backend, combined_dim, blocking_config, emb_specs, vq, es);
    let all_ids: Vec<&String> = ids.iter().collect();

    encode_and_upsert(
        &*index,
        &all_ids,
        records,
        emb_specs,
        encoder,
        combined_dim,
        is_a_side,
        side_enum,
        side,
    )?;

    let build_elapsed = build_start.elapsed();
    info!(
        side = side,
        vecs = index.len(),
        elapsed_s = format!("{:.1}", build_elapsed.as_secs_f64()).as_str(),
        records_per_sec = format!("{:.0}", ids.len() as f64 / build_elapsed.as_secs_f64()).as_str(),
        "combined embedding index built"
    );

    // Save to cache.
    if let Some(ref cache_path) = cache_path_opt {
        ensure_parent(cache_path);
        if let Err(e) = index.save(cache_path) {
            warn!(side = side, error = %e, "failed to save combined index cache");
        } else {
            let m = make_manifest(
                current_spec_hash,
                current_blocking_hash,
                current_model.to_string(),
                ids.len(),
                current_fp,
            );
            if let Err(e) = write_manifest(cache_path, &m) {
                warn!(side = side, error = %e, "could not write manifest");
            }
            info!(
                side = side,
                path = %cache_path.display(),
                "saved combined index cache"
            );
        }
    }

    Ok(Some(index))
}

// ---------------------------------------------------------------------------
// Internal helpers for build_or_load_combined_index
// ---------------------------------------------------------------------------

/// Encode `ids` in batches and upsert combined vectors into `index`.
///
/// One ONNX call per field per batch; fields are interleaved into combined
/// vectors before upserting. This is shared between cold build and incremental
/// encoding.
#[allow(clippy::too_many_arguments)]
fn encode_and_upsert(
    index: &dyn VectorDB,
    ids: &[&String],
    records: &dyn IndexRecords,
    emb_specs: &[(String, String, f64)],
    encoder: &dyn Encoder,
    combined_dim: usize,
    is_a_side: bool,
    side_enum: Side,
    side_label: &str,
) -> Result<(), MelderError> {
    if ids.is_empty() {
        return Ok(());
    }
    let batch_size = encoder.encode_batch_size().max(64);
    let total = ids.len();
    let done_counter = AtomicUsize::new(0);

    // Tokenization uses nested Rayon work while holding an encoder session
    // mutex. Outer encoding jobs must not share that Rayon queue: a worker
    // waiting for tokenization could steal another encoding job and block on
    // a session whose suspended call cannot finish. Scoped OS workers keep
    // session acquisition outside Rayon, even when our caller is a Rayon job.
    let process_chunk = |chunk: &[&String]| {
        let mut combined_vecs: Vec<Vec<f32>> = vec![Vec::with_capacity(combined_dim); chunk.len()];

        for (field_a, field_b, weight) in emb_specs {
            let field_name = if is_a_side { field_a } else { field_b };
            let texts: Vec<String> = chunk
                .iter()
                .map(|id| {
                    Ok(records
                        .record(id.as_str())?
                        .get(field_name)
                        .map(|v| v.trim().to_string())
                        .unwrap_or_default())
                })
                .collect::<Result<_, MelderError>>()?;

            let text_refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
            let vecs = encoder.encode(&text_refs).map_err(MelderError::Encoder)?;

            let sqrt_w = weight.sqrt() as f32;
            for (i, mut vec) in vecs.into_iter().enumerate() {
                for v in &mut vec {
                    *v *= sqrt_w;
                }
                combined_vecs[i].extend_from_slice(&vec);
            }
        }

        for (i, id) in chunk.iter().enumerate() {
            let record = records.record(id.as_str())?;
            index
                .upsert(id, &combined_vecs[i], &record, side_enum)
                .map_err(|e| MelderError::Other(anyhow::anyhow!("{}", e)))?;
        }

        let done = done_counter.fetch_add(chunk.len(), Ordering::Relaxed) + chunk.len();
        // Log progress periodically — roughly every 1024 records.
        if done % 1024 < batch_size || done >= total {
            let pct = done as f64 / total as f64 * 100.0;
            info!(
                side = side_label,
                encoded = done,
                total = total,
                pct = format!("{:.0}", pct).as_str(),
                "embedding encoding progress"
            );
        }

        Ok::<(), MelderError>(())
    };

    let chunk_count = total.div_ceil(batch_size);
    let worker_count = encoder.pool_size().max(1).min(chunk_count);
    let next_chunk = AtomicUsize::new(0);
    let cancelled = AtomicBool::new(false);

    thread::scope(|scope| {
        let mut workers = Vec::with_capacity(worker_count);
        let mut first_error = None;
        for worker_id in 0..worker_count {
            let worker = thread::Builder::new()
                .name(format!("meld-encode-{worker_id}"))
                .spawn_scoped(scope, || {
                    while !cancelled.load(Ordering::Relaxed) {
                        let chunk_id = next_chunk.fetch_add(1, Ordering::Relaxed);
                        if chunk_id >= chunk_count {
                            break;
                        }
                        let start = chunk_id * batch_size;
                        let end = (start + batch_size).min(total);
                        // Cancel immediately on panic too, rather than waiting
                        // for the caller to reach this worker's join handle.
                        let result =
                            catch_unwind(AssertUnwindSafe(|| process_chunk(&ids[start..end])))
                                .unwrap_or_else(|_| {
                                    Err(MelderError::Other(anyhow::anyhow!(
                                        "encoding worker panicked"
                                    )))
                                });
                        if let Err(error) = result {
                            cancelled.store(true, Ordering::Relaxed);
                            return Err(error);
                        }
                    }
                    Ok(())
                });
            match worker {
                Ok(worker) => workers.push(worker),
                Err(error) => {
                    cancelled.store(true, Ordering::Relaxed);
                    first_error = Some(MelderError::Other(anyhow::anyhow!(
                        "encoding worker spawn: {error}"
                    )));
                    break;
                }
            }
        }

        // Join every worker, including on error, so no encoding or upserts
        // continue after this function returns to its caller.
        for worker in workers {
            let result = worker.join().unwrap_or_else(|_| {
                Err(MelderError::Other(anyhow::anyhow!(
                    "encoding worker panicked"
                )))
            });
            if let Err(error) = result {
                cancelled.store(true, Ordering::Relaxed);
                first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(()), Err)
    })
}

/// Create parent directories for `path` if they don't exist.
fn ensure_parent(path: &Path) {
    if let Some(parent) = path.parent()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent).ok();
    }
}

// ---------------------------------------------------------------------------
// Tests for new combined-index functions
// ---------------------------------------------------------------------------

#[cfg(test)]
mod combined_tests {
    use super::*;

    #[test]
    fn native_store_cache_diffs_same_count_contents() -> Result<(), Box<dyn std::error::Error>> {
        use crate::store::{RecordStore, memory::MemoryStore};
        use std::sync::atomic::{AtomicUsize, Ordering};
        #[derive(Debug)]
        struct CountingEncoder(AtomicUsize);
        impl Encoder for CountingEncoder {
            fn encode(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, crate::error::EncoderError> {
                self.0.fetch_add(texts.len(), Ordering::SeqCst);
                Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
            }
            fn dim(&self) -> usize {
                2
            }
            fn pool_size(&self) -> usize {
                1
            }
            fn encode_batch_size(&self) -> usize {
                32
            }
        }
        let config: Config = serde_yaml::from_str(
            r#"
job: { name: cache }
datasets:
  a: { id_field: id }
  b: { id_field: id }
vector_backend: flat
blocking: { enabled: false }
embeddings: { model: test }
match_fields: [{ field_a: name, field_b: name, method: embedding, weight: 1.0 }]
thresholds: { auto_match: 0.9, review_floor: 0.5 }
"#,
        )?;
        let dir = tempfile::tempdir()?;
        let cache = dir.path().to_str().ok_or("cache path")?;
        let encoder = CountingEncoder(AtomicUsize::new(0));
        let store = MemoryStore::new(&config.blocking);
        let ids = vec!["1".to_string()];
        for (text, expected) in [("old", 1), ("old", 1), ("changed", 2)] {
            store.insert(Side::A, "1", &Record::from([("name".into(), text.into())]))?;
            let index = build_or_load_store_index(
                "flat",
                Some(cache),
                &store,
                &ids,
                &config,
                true,
                &encoder,
                None,
            )?;
            assert_eq!(
                index.as_ref().map(|i| i.len()),
                Some(1),
                "index retains count"
            );
            assert_eq!(
                encoder.0.load(Ordering::SeqCst),
                expected,
                "cold/warm/changed encoding count"
            );
        }
        Ok(())
    }

    #[test]
    fn spec_hash_deterministic() {
        let specs = vec![
            (
                "legal_name".to_string(),
                "counterparty_name".to_string(),
                0.55_f64,
            ),
            (
                "short_name".to_string(),
                "counterparty_name".to_string(),
                0.20_f64,
            ),
        ];
        let h1 = spec_hash(&specs, "f32");
        let h2 = spec_hash(&specs, "f32");
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 8);
    }

    #[test]
    fn spec_hash_changes_on_weight_change() {
        let specs1 = vec![("f_a".to_string(), "f_b".to_string(), 0.55_f64)];
        let specs2 = vec![("f_a".to_string(), "f_b".to_string(), 0.60_f64)];
        assert_ne!(spec_hash(&specs1, "f32"), spec_hash(&specs2, "f32"));
    }

    #[test]
    fn spec_hash_changes_on_field_change() {
        let specs1 = vec![("name_a".to_string(), "name_b".to_string(), 0.55_f64)];
        let specs2 = vec![("other_a".to_string(), "name_b".to_string(), 0.55_f64)];
        assert_ne!(spec_hash(&specs1, "f32"), spec_hash(&specs2, "f32"));
    }

    #[test]
    fn spec_hash_empty() {
        let h = spec_hash(&[], "f32");
        assert_eq!(h.len(), 8);
    }

    #[test]
    fn spec_hash_changes_on_quantization() {
        let specs = vec![("f_a".to_string(), "f_b".to_string(), 0.55_f64)];
        let h_f32 = spec_hash(&specs, "f32");
        let h_f16 = spec_hash(&specs, "f16");
        let h_bf16 = spec_hash(&specs, "bf16");
        assert_ne!(h_f32, h_f16, "f32 and f16 should produce different hashes");
        assert_ne!(
            h_f32, h_bf16,
            "f32 and bf16 should produce different hashes"
        );
        assert_ne!(
            h_f16, h_bf16,
            "f16 and bf16 should produce different hashes"
        );
    }

    #[test]
    fn combined_cache_path_format() {
        let path = combined_cache_path("bench/cache", "a", "a3f7c2b1");
        let expected = Path::new("bench/cache").join("a.combined_embedding_a3f7c2b1.index");
        assert_eq!(path, expected);
    }

    #[test]
    fn encode_combined_vector_empty_specs() {
        let pool = crate::encoder::EncoderPool::new(crate::encoder::EncoderOptions {
            model_name: "all-MiniLM-L6-v2".to_string(),
            pool_size: 1,
            quantized: false,
            gpu: false,
            encode_batch_size: None,
        })
        .expect("encoder init");
        let record: Record = std::collections::HashMap::new();
        let vec = encode_combined_vector(&record, &[], &pool, true).unwrap();
        assert!(vec.is_empty());
    }

    #[test]
    fn encode_combined_vector_single_field_dimension() {
        let pool = crate::encoder::EncoderPool::new(crate::encoder::EncoderOptions {
            model_name: "all-MiniLM-L6-v2".to_string(),
            pool_size: 1,
            quantized: false,
            gpu: false,
            encode_batch_size: None,
        })
        .expect("encoder init");
        let mut record: Record = std::collections::HashMap::new();
        record.insert("legal_name".to_string(), "Acme Corp".to_string());
        let specs = vec![(
            "legal_name".to_string(),
            "counterparty_name".to_string(),
            1.0_f64,
        )];
        let vec = encode_combined_vector(&record, &specs, &pool, true).unwrap();
        assert_eq!(vec.len(), pool.dim());
    }

    #[test]
    fn encode_combined_vector_two_fields_dimension() {
        let pool = crate::encoder::EncoderPool::new(crate::encoder::EncoderOptions {
            model_name: "all-MiniLM-L6-v2".to_string(),
            pool_size: 1,
            quantized: false,
            gpu: false,
            encode_batch_size: None,
        })
        .expect("encoder init");
        let mut record: Record = std::collections::HashMap::new();
        record.insert("legal_name".to_string(), "Acme Corp".to_string());
        record.insert("short_name".to_string(), "Acme".to_string());
        let specs = vec![
            (
                "legal_name".to_string(),
                "counterparty_name".to_string(),
                0.55_f64,
            ),
            (
                "short_name".to_string(),
                "counterparty_name".to_string(),
                0.20_f64,
            ),
        ];
        let vec = encode_combined_vector(&record, &specs, &pool, true).unwrap();
        assert_eq!(vec.len(), pool.dim() * 2);
    }

    #[test]
    fn encode_combined_vector_missing_field_no_panic() {
        let pool = crate::encoder::EncoderPool::new(crate::encoder::EncoderOptions {
            model_name: "all-MiniLM-L6-v2".to_string(),
            pool_size: 1,
            quantized: false,
            gpu: false,
            encode_batch_size: None,
        })
        .expect("encoder init");
        let record: Record = std::collections::HashMap::new(); // no fields
        let specs = vec![(
            "legal_name".to_string(),
            "counterparty_name".to_string(),
            0.55_f64,
        )];
        let vec = encode_combined_vector(&record, &specs, &pool, true).unwrap();
        // Should succeed with empty string encoded
        assert_eq!(vec.len(), pool.dim());
    }

    #[test]
    fn encode_combined_vector_dot_product_equals_weighted_cosine_sum() {
        // Mathematical property: dot(combined_A, combined_B) = Σᵢ wᵢ·cosᵢ
        let pool = crate::encoder::EncoderPool::new(crate::encoder::EncoderOptions {
            model_name: "all-MiniLM-L6-v2".to_string(),
            pool_size: 1,
            quantized: false,
            gpu: false,
            encode_batch_size: None,
        })
        .expect("encoder init");

        let w1 = 0.55_f64;
        let w2 = 0.20_f64;

        let specs = vec![
            ("f1_a".to_string(), "f1_b".to_string(), w1),
            ("f2_a".to_string(), "f2_b".to_string(), w2),
        ];

        // Build A record
        let mut rec_a: Record = std::collections::HashMap::new();
        rec_a.insert("f1_a".to_string(), "Goldman Sachs".to_string());
        rec_a.insert("f2_a".to_string(), "GS".to_string());

        // Build B record (for is_a_side=false, uses field_b names)
        let mut rec_b: Record = std::collections::HashMap::new();
        rec_b.insert("f1_b".to_string(), "Goldman Sachs Group".to_string());
        rec_b.insert("f2_b".to_string(), "Goldman Sachs".to_string());

        let combined_a = encode_combined_vector(&rec_a, &specs, &pool, true).unwrap();
        let combined_b = encode_combined_vector(&rec_b, &specs, &pool, false).unwrap();

        // dot(combined_A, combined_B) should ≈ w1·cos1 + w2·cos2
        let combined_dot: f32 = combined_a
            .iter()
            .zip(combined_b.iter())
            .map(|(a, b)| a * b)
            .sum();

        // Per-field unit vecs
        let dim = pool.dim();
        let a1 = pool.encode_one("Goldman Sachs").unwrap();
        let b1 = pool.encode_one("Goldman Sachs Group").unwrap();
        let cos1: f32 = a1.iter().zip(b1.iter()).map(|(a, b)| a * b).sum();

        let a2 = pool.encode_one("GS").unwrap();
        let b2 = pool.encode_one("Goldman Sachs").unwrap();
        let cos2: f32 = a2.iter().zip(b2.iter()).map(|(a, b)| a * b).sum();

        let expected = w1 as f32 * cos1 + w2 as f32 * cos2;

        assert!(
            (combined_dot - expected).abs() < 0.001,
            "dot(combined_A, combined_B)={:.4} expected Σwᵢ·cosᵢ={:.4} (dim={})",
            combined_dot,
            expected,
            dim
        );
    }
}
