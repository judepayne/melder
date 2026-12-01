//! MatchState: composite struct holding datasets, combined index, and encoder pool.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::config::Config;
use crate::data;
use crate::encoder::{Encoder, EncoderOptions, EncoderPool};
use crate::error::MelderError;
use crate::models::Side;
use crate::store::RecordStore;
use crate::store::memory::MemoryStore;
use crate::vectordb::{self, VectorDB};

/// Construct the encoder for the given config.
///
/// Branches on `embeddings.remote_encoder_cmd`: if set, spawns a
/// `SubprocessEncoder` pool; otherwise constructs the local ONNX
/// `EncoderPool`. Both return `Arc<dyn Encoder>` so downstream code is
/// oblivious to the backend.
///
/// `force_cpu` is honoured only for the local ONNX path (live mode sets
/// this to `true` — GPU does not improve single-record latency).
pub(crate) fn build_encoder(
    config: &Config,
    force_cpu: bool,
) -> Result<Arc<dyn Encoder>, MelderError> {
    build_encoder_resources(
        &config.embeddings.model,
        config.embeddings.remote_encoder_cmd.as_deref(),
        &config.performance,
        force_cpu,
    )
}

/// Construct an encoder independently of a paired job configuration.
pub(crate) fn build_encoder_resources(
    model: &str,
    remote_encoder_cmd: Option<&str>,
    performance: &crate::config::schema::PerformanceConfig,
    force_cpu: bool,
) -> Result<Arc<dyn Encoder>, MelderError> {
    if let Some(cmd) = remote_encoder_cmd.filter(|s| !s.trim().is_empty()) {
        // Remote path: validation guarantees pool_size is set.
        let pool_size = performance
            .encoder_pool_size
            .expect("validated: encoder_pool_size required with remote_encoder_cmd");
        let batch_size = performance.encoder_batch_size.unwrap_or(256);
        let timeout_ms = performance.encoder_call_timeout_ms.unwrap_or(60_000);
        eprintln!(
            "Initializing remote encoder (cmd={:?}, pool_size={}, timeout_ms={})...",
            cmd, pool_size, timeout_ms
        );
        let enc = crate::encoder::subprocess::SubprocessEncoder::new(
            cmd.to_string(),
            pool_size,
            batch_size,
            std::time::Duration::from_millis(timeout_ms),
        )
        .map_err(MelderError::Encoder)?;
        eprintln!(
            "Remote encoder ready (dim={}, model_id={})",
            enc.dim(),
            enc.model_id()
        );
        Ok(Arc::new(enc))
    } else {
        let gpu = !force_cpu && performance.encoder_device.as_deref() == Some("gpu");
        let pool_size = performance.encoder_pool_size.unwrap_or_else(|| {
            if gpu {
                let cores = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4);
                let default = ((cores as f64 * 0.6).round() as usize).max(2);
                eprintln!(
                    "NOTE: encoder_pool_size not set — defaulting to {} for GPU \
                     (~60% of {} cores). Set explicitly to tune.",
                    default, cores
                );
                default
            } else {
                1
            }
        });
        eprintln!(
            "Initializing encoder pool (model={}, pool_size={}, device={})...",
            model,
            pool_size,
            if gpu { "gpu" } else { "cpu" }
        );
        let pool = EncoderPool::new(EncoderOptions {
            model_name: model.to_owned(),
            pool_size,
            quantized: performance.quantized,
            gpu,
            encode_batch_size: performance.encoder_batch_size,
        })
        .map_err(MelderError::Encoder)?;
        Ok(Arc::new(pool))
    }
}

/// Options controlling what to load.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// Whether to load dataset B (false for batch mode where B is streamed).
    pub load_b: bool,
    /// Whether this is batch mode (affects cache paths used).
    pub batch_mode: bool,
}

/// Composite state holding everything needed for matching.
pub struct MatchState {
    pub config: Config,
    /// Record store (in-memory DashMap).
    pub store: Arc<dyn RecordStore>,
    pub ids_a: Vec<String>,
    /// Combined embedding index for side A. None if no embedding fields configured.
    pub combined_index_a: Option<Box<dyn VectorDB>>,
    pub ids_b: Option<Vec<String>>,
    /// Combined embedding index for side B. None if not loaded or no embedding fields.
    pub combined_index_b: Option<Box<dyn VectorDB>>,
    /// The encoder: local `EncoderPool` (ONNX via fastembed) or a
    /// `SubprocessEncoder` (user-supplied remote script), selected at
    /// load time based on `embeddings.remote_encoder_cmd`.
    pub encoder_pool: Arc<dyn Encoder>,
}

impl std::fmt::Debug for MatchState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MatchState")
            .field("records_a", &self.store.len(Side::A).unwrap_or(0))
            .field(
                "combined_index_a",
                &self.combined_index_a.as_ref().map(|i| i.len()),
            )
            .field(
                "records_b",
                &if self.ids_b.is_some() {
                    Some(self.store.len(Side::B).unwrap_or(0))
                } else {
                    None
                },
            )
            .field(
                "combined_index_b",
                &self.combined_index_b.as_ref().map(|i| i.len()),
            )
            .finish()
    }
}

/// Load the full match state: datasets, caches, encoder pool.
pub fn load_state(config: Config, opts: &LoadOptions) -> Result<MatchState, MelderError> {
    load_state_at(config, opts, Path::new("."), "legacy")
}

/// Load state with connector working directory and shared run identity.
pub fn load_state_at(
    config: Config,
    opts: &LoadOptions,
    cwd: &Path,
    run_id: &str,
) -> Result<MatchState, MelderError> {
    let start = Instant::now();

    // 1. Create encoder (local or remote — branch on config). Batch mode
    //    honours `encoder_device: gpu` when set.
    let encoder_pool = build_encoder(&config, false)?;
    eprintln!(
        "Encoder ready (dim={}), took {:.1}s",
        encoder_pool.dim(),
        start.elapsed().as_secs_f64()
    );

    if opts.batch_mode {
        let store = Arc::new(MemoryStore::new(&config.blocking));
        let ids_a = ingest_batch_at(store.as_ref(), &config, Side::A, cwd, run_id)?;
        let combined_index_a = vectordb::build_or_load_store_index(
            &config.vector_backend,
            Some(&config.embeddings.a_cache_dir),
            store.as_ref(),
            &ids_a,
            &config,
            true,
            encoder_pool.as_ref(),
            batch_input_fingerprint(&config, Side::A),
        )?;
        let (ids_b, combined_index_b) = if opts.load_b {
            let ids = ingest_batch_at(store.as_ref(), &config, Side::B, cwd, run_id)?;
            let index = vectordb::build_or_load_store_index(
                &config.vector_backend,
                config.embeddings.b_cache_dir.as_deref(),
                store.as_ref(),
                &ids,
                &config,
                false,
                encoder_pool.as_ref(),
                batch_input_fingerprint(&config, Side::B),
            )?;
            (Some(ids), index)
        } else {
            (None, None)
        };
        return Ok(MatchState {
            config,
            store,
            ids_a,
            combined_index_a,
            ids_b,
            combined_index_b,
            encoder_pool,
        });
    }

    // 2. Load dataset A
    let a_start = Instant::now();
    let (records_a, ids_a) = data::load_dataset(
        Path::new(&config.datasets.a.path),
        &config.datasets.a.id_field,
        &config.required_fields_a,
        config.datasets.a.format.as_deref(),
    )
    .map_err(MelderError::Data)?;
    eprintln!(
        "Loaded dataset A: {} records in {:.1}s",
        records_a.len(),
        a_start.elapsed().as_secs_f64()
    );

    // 3. Build/load A-side combined embedding index
    let combined_index_a = vectordb::build_or_load_combined_index(
        &config.vector_backend,
        Some(&config.embeddings.a_cache_dir),
        &records_a,
        &ids_a,
        &config,
        true,
        encoder_pool.as_ref(),
        false,
        batch_input_fingerprint(&config, Side::A),
    )?;

    // 4. Optionally load dataset B
    let (records_b, ids_b, combined_index_b) = if opts.load_b {
        let b_start = Instant::now();
        let (recs, ids) = data::load_dataset(
            Path::new(&config.datasets.b.path),
            &config.datasets.b.id_field,
            &config.required_fields_b,
            config.datasets.b.format.as_deref(),
        )
        .map_err(MelderError::Data)?;
        eprintln!(
            "Loaded dataset B: {} records in {:.1}s",
            recs.len(),
            b_start.elapsed().as_secs_f64()
        );

        // Build/load B-side combined embedding index
        let idx = vectordb::build_or_load_combined_index(
            &config.vector_backend,
            config.embeddings.b_cache_dir.as_deref(),
            &recs,
            &ids,
            &config,
            false,
            encoder_pool.as_ref(),
            false,
            batch_input_fingerprint(&config, Side::B),
        )?;

        (Some(recs), Some(ids), idx)
    } else {
        (None, None, None)
    };

    // 5. Build in-memory store from loaded records.
    let store = Arc::new(MemoryStore::from_records(
        records_a,
        records_b.unwrap_or_default(),
        &config.blocking,
    ));

    let total = start.elapsed();
    eprintln!(
        "State loaded in {:.1}s (A: {} records{})",
        total.as_secs_f64(),
        store.len(Side::A).unwrap_or(0),
        if ids_b.is_some() {
            format!(", B: {} records", store.len(Side::B).unwrap_or(0))
        } else {
            String::new()
        },
    );

    Ok(MatchState {
        config,
        store,
        ids_a,
        combined_index_a,
        ids_b,
        combined_index_b,
        encoder_pool,
    })
}

/// File fingerprints are trusted only for file-backed sources.
pub(crate) fn batch_input_fingerprint(config: &Config, side: Side) -> Option<&Path> {
    let dataset = if side == Side::A {
        &config.datasets.a
    } else {
        &config.datasets.b
    };
    if dataset.source.is_some() {
        None
    } else {
        Some(Path::new(&dataset.path))
    }
}

/// Ingest the configured source directly into the authoritative store.
pub(crate) fn ingest_batch_at(
    store: &dyn RecordStore,
    config: &Config,
    side: Side,
    cwd: &Path,
    run_id: &str,
) -> Result<Vec<String>, MelderError> {
    let dataset = if side == Side::A {
        &config.datasets.a
    } else {
        &config.datasets.b
    };
    if let Some(source) = &dataset.source {
        #[cfg(feature = "connector-ipc")]
        {
            let mut source = crate::batch::connector::CommandSource::new(
                source.command.clone(),
                cwd.to_owned(),
                side,
                run_id.to_owned(),
            );
            crate::batch::io::ingest_source(&mut source, side, &dataset.id_field, |id, record| {
                if store
                    .insert(side, &id, &record)
                    .map_err(|e| e.to_string())?
                    .is_some()
                {
                    return Err(format!("duplicate record ID: {id}"));
                }
                store
                    .blocking_insert(side, &id, &record)
                    .map_err(|e| e.to_string())
            })
            .map_err(|e| MelderError::Other(anyhow::anyhow!(e)))?;
            let mut ids = store
                .ids(side)
                .map_err(|e| MelderError::Other(anyhow::anyhow!(e)))?;
            ids.sort();
            return Ok(ids);
        }
        #[cfg(not(feature = "connector-ipc"))]
        {
            let _ = (source, cwd, run_id);
            return Err(MelderError::Other(anyhow::anyhow!(
                "command connectors feature is disabled"
            )));
        }
    }
    ingest_batch_file(store, config, side)
}

/// Stream a file into the existing store, retaining only its sorted ID index.
pub(crate) fn ingest_batch_file(
    store: &dyn crate::store::RecordStore,
    config: &Config,
    side: Side,
) -> Result<Vec<String>, MelderError> {
    let (dataset, fields) = if side == Side::A {
        (&config.datasets.a, &config.required_fields_a)
    } else {
        (&config.datasets.b, &config.required_fields_b)
    };
    data::try_stream_dataset(
        Path::new(&dataset.path),
        &dataset.id_field,
        fields,
        dataset.format.as_deref(),
        10_000,
        &mut |rows| {
            for (id, record) in rows {
                if store
                    .insert(side, &id, &record)
                    .map_err(|e| crate::error::DataError::Parse(e.to_string()))?
                    .is_some()
                {
                    return Err(crate::error::DataError::DuplicateId {
                        id,
                        path: dataset.path.clone(),
                    });
                }
                store
                    .blocking_insert(side, &id, &record)
                    .map_err(|e| crate::error::DataError::Parse(e.to_string()))?;
            }
            Ok(())
        },
    )
    .map_err(MelderError::Data)?;
    let mut ids = store
        .ids(side)
        .map_err(|e| MelderError::Other(anyhow::anyhow!(e)))?;
    ids.sort();
    Ok(ids)
}

#[cfg(test)]
mod batch_ingestion_tests {
    use super::*;

    #[test]
    fn streamed_batch_ids_and_records_match_loader() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("a.csv");
        std::fs::write(&path, "id,name\nz,Zed\na,Acme\n")?;
        let mut config: Config = serde_yaml::from_str(
            r#"
job: { name: streamed }
thresholds: { auto_match: 0.9, review_floor: 0.5 }
datasets:
  a: { path: unused, id_field: id }
  b: { path: unused, id_field: id }
blocking: { enabled: false }
match_fields:
  - { field_a: name, field_b: name, method: fuzzy, weight: 1.0 }
"#,
        )?;
        config.datasets.a.path = path.to_string_lossy().into_owned();
        let store = MemoryStore::new(&config.blocking);
        let ids = ingest_batch_file(&store, &config, Side::A)?;
        assert_eq!(ids, vec!["a", "z"], "batch query ordering stays sorted");
        assert_eq!(
            store
                .get(Side::A, "a")?
                .and_then(|r| r.get("name").cloned()),
            Some("Acme".into()),
            "records are retained in the authoritative store"
        );
        std::fs::write(&path, "id,name\na,First\na,Second\n")?;
        let fresh = MemoryStore::new(&config.blocking);
        assert!(
            matches!(
                ingest_batch_file(&fresh, &config, Side::A),
                Err(MelderError::Data(
                    crate::error::DataError::DuplicateId { .. }
                ))
            ),
            "memory file ingestion must reject duplicate IDs"
        );
        Ok(())
    }
}

#[cfg(all(test, feature = "connector-ipc", unix))]
mod command_ingestion_tests {
    use super::*;
    use arrow_array::{RecordBatch, StringArray};
    use arrow_ipc::writer::StreamWriter;
    use arrow_schema::{DataType, Field, Schema};

    #[test]
    fn file_and_command_share_authoritative_store() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("a.csv");
        std::fs::write(&file, "id,name\na,Acme\n")?;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["b"])),
                Arc::new(StringArray::from(vec!["Acme"])),
            ],
        )?;
        let mut bytes = Vec::new();
        {
            let mut writer = StreamWriter::try_new(&mut bytes, &schema)?;
            writer.write(&batch)?;
            writer.finish()?;
        }
        std::fs::write(dir.path().join("source.arrow"), bytes)?;
        let mut config: Config = serde_yaml::from_str(
            r#"
job: { name: mixed }
thresholds: { auto_match: 0.9, review_floor: 0.5 }
datasets:
  a: { path: unused, id_field: id }
  b: { source: { command: [/bin/cat, source.arrow] }, id_field: id }
blocking: { enabled: false }
match_fields:
  - { field_a: name, field_b: name, method: fuzzy, weight: 1.0 }
"#,
        )?;
        config.datasets.a.path = file.to_string_lossy().into_owned();
        let store = MemoryStore::new(&config.blocking);
        assert_eq!(
            ingest_batch_at(&store, &config, Side::A, dir.path(), "mixed")?,
            vec!["a"]
        );
        assert_eq!(
            ingest_batch_at(&store, &config, Side::B, dir.path(), "mixed")?,
            vec!["b"]
        );
        config.required_fields_a = vec!["name".into()];
        config.required_fields_b = vec!["name".into()];
        let (sqlite, _, _writer) = crate::store::sqlite::open_sqlite(
            &dir.path().join("scratch.db"),
            &config.blocking,
            None,
            &config.required_fields_a,
            &config.required_fields_b,
        )?;
        assert_eq!(
            ingest_batch_at(&sqlite, &config, Side::A, dir.path(), "mixed")?,
            vec!["a"]
        );
        assert_eq!(
            ingest_batch_at(&sqlite, &config, Side::B, dir.path(), "mixed")?,
            vec!["b"]
        );
        assert_eq!(
            sqlite
                .get(Side::B, "b")?
                .and_then(|r| r.get("name").cloned()),
            Some("Acme".into())
        );
        assert!(
            batch_input_fingerprint(&config, Side::B).is_none(),
            "command output cannot trust a file fingerprint"
        );
        assert_eq!(
            store
                .get(Side::B, "b")?
                .and_then(|r| r.get("name").cloned()),
            Some("Acme".into())
        );
        Ok(())
    }
}
