//! Fallible orchestration for file-backed batch jobs.

use std::path::Path;
use std::sync::Arc;

use crate::crossmap::CrossMapOps;
use crate::models::Side;
use crate::store::{RecordCollection, ScopedCollection};

/// Run the built-in file bindings without terminating the host process.
pub fn run_file_batch(
    cfg: crate::config::Config,
    dry_run: bool,
    verbose: bool,
    limit: Option<usize>,
) -> anyhow::Result<()> {
    run_file_batch_at(cfg, dry_run, verbose, limit, Path::new("."))
}

/// Run file and command bindings relative to the configuration directory.
pub fn run_file_batch_at(
    cfg: crate::config::Config,
    dry_run: bool,
    verbose: bool,
    limit: Option<usize>,
    cwd: &Path,
) -> anyhow::Result<()> {
    let cwd = if cwd.is_absolute() {
        cwd.to_owned()
    } else {
        std::env::current_dir()?.join(cwd)
    };
    let cwd = cwd.as_path();
    // Only child processes use the config directory. Legacy file bindings retain their paths.
    let run_id = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    );
    if dry_run && (cfg.datasets.a.source.is_some() || cfg.datasets.b.source.is_some()) {
        eprintln!("Dry run: command sources will not be opened; record counts unavailable");
        return Ok(());
    }
    if cfg.batch.db_path.is_some() {
        run_sqlite(cfg, dry_run, verbose, limit, cwd, &run_id)
    } else {
        run_memory(cfg, dry_run, verbose, limit, cwd, &run_id)
    }
}

/// In-memory batch path (existing behavior).
fn run_memory(
    cfg: crate::config::Config,
    dry_run: bool,
    verbose: bool,
    limit: Option<usize>,
    cwd: &Path,
    run_id: &str,
) -> anyhow::Result<()> {
    // Load state: A records + A combined index + encoder pool
    let opts = crate::state::LoadOptions {
        load_b: false,
        batch_mode: true,
    };

    let state = match crate::state::state::load_state_at(cfg, &opts, cwd, run_id) {
        Ok(s) => s,
        Err(e) => {
            anyhow::bail!("Failed to load state: {}", e);
        }
    };

    // Load crossmap
    let crossmap_path = state
        .config
        .cross_map
        .path
        .as_deref()
        .unwrap_or("crossmap.csv");
    let crossmap = load_crossmap(crossmap_path, &state.config)?;
    let exclusions = load_exclusions(&state.config)?;

    // Dry-run
    if dry_run {
        let mut b_ids = std::collections::HashSet::new();
        crate::data::try_stream_dataset(
            Path::new(&state.config.datasets.b.path),
            &state.config.datasets.b.id_field,
            &state.config.required_fields_b,
            state.config.datasets.b.format.as_deref(),
            10_000,
            &mut |rows| {
                for (id, _) in rows {
                    if !b_ids.insert(id.clone()) {
                        return Err(crate::error::DataError::DuplicateId {
                            id,
                            path: state.config.datasets.b.path.clone(),
                        });
                    }
                }
                Ok(())
            },
        )?;
        let b_count = b_ids.len();
        print_dry_run(
            &state.config,
            ScopedCollection::new(state.store.as_ref(), Side::A)
                .len()
                .unwrap_or(0),
            b_count,
            &crossmap,
            limit,
        );
        return Ok(());
    }

    // Load B records and insert into store + build B embedding index
    let b_start = std::time::Instant::now();
    let b_ids = crate::state::state::ingest_batch_at(
        state.store.as_ref(),
        &state.config,
        Side::B,
        cwd,
        run_id,
    )?;
    eprintln!(
        "Loaded {} B records in {:.1}s",
        b_ids.len(),
        b_start.elapsed().as_secs_f64()
    );
    let combined_index_b = crate::vectordb::build_or_load_store_index(
        &state.config.vector_backend,
        state.config.embeddings.b_cache_dir.as_deref(),
        state.store.as_ref(),
        &b_ids,
        &state.config,
        false,
        state.encoder_pool.as_ref(),
        crate::state::state::batch_input_fingerprint(&state.config, Side::B),
    )?;

    // Open match log for batch event-sourcing.
    let output_dir = state
        .config
        .output
        .csv_dir_path
        .as_deref()
        .map(std::path::Path::new)
        .unwrap_or(std::path::Path::new("."));
    let log_kind = if state.config.batch.assignment.graph_mode().is_some() {
        "graph.match_log"
    } else {
        "match_log"
    };
    let ml_base = output_dir.join(format!("{}.{log_kind}.ndjson", state.config.job.name));
    let match_log = match crate::state::match_log::MatchLog::open(&ml_base) {
        Ok(ml) => Some(std::sync::Arc::new(ml)),
        Err(e)
            if state.config.scoring_log.enabled
                || state.config.batch.assignment.graph_mode().is_some() =>
        {
            anyhow::bail!("Failed to open batch run log: {e}");
        }
        Err(e) => {
            eprintln!(
                "Warning: failed to open match log: {} — continuing without",
                e
            );
            None
        }
    };

    // Graph evidence is bound to the actual timestamped run, not the job name.
    let graph_log_path = match_log
        .as_ref()
        .filter(|_| {
            state.config.scoring_log.enabled || state.config.batch.assignment.graph_mode().is_some()
        })
        .map(|log| log.path().to_path_buf());
    if let Some(path) = &graph_log_path {
        match crate::output::scoring_log::graph_scoring_path(path) {
            Ok(None) => {}
            Ok(Some(_)) => {
                anyhow::bail!("Graph scoring evidence already exists for this run");
            }
            Err(e) => {
                anyhow::bail!("Failed to inspect graph scoring evidence: {e}");
            }
        }
    }
    // Open scoring log if enabled.
    let (sl_sender, sl_writer) = if state.config.scoring_log.enabled {
        let sl_base = output_dir.join(format!("{}.scoring_log", state.config.job.name));
        let manifest = crate::output::OutputManifest::from_config(&state.config);
        let use_zstd = state.config.scoring_log.compression != "none";
        let opened = if let Some(path) = &graph_log_path {
            crate::output::scoring_log::open_graph_scoring_log(path, use_zstd, &manifest)
        } else {
            crate::output::scoring_log::open_scoring_log(&sl_base, use_zstd, &manifest)
        };
        match opened {
            Ok((sender, writer)) => (Some(sender), Some(writer)),
            Err(e) => anyhow::bail!("Failed to open batch scoring evidence: {e}"),
        }
    } else {
        (None, None)
    };

    // Use this run's log, not all previous segments with the same job name.
    if let Some(path) = &graph_log_path {
        eprintln!("Batch graph log: {}", path.display());
    }
    // Run batch engine
    let result = match crate::batch::run_batch(
        &state.config,
        state.store.as_ref(),
        state.combined_index_a.as_deref(),
        combined_index_b.as_deref(),
        &crossmap,
        &exclusions,
        limit,
        false,
        match_log,
        sl_sender.as_ref(),
    ) {
        Ok(r) => r,
        Err(e) => {
            drop(sl_sender);
            drop(sl_writer);
            anyhow::bail!("Batch matching failed: {}", e);
        }
    };

    // Get scoring log path before shutting down writer.
    let sl_path = sl_writer.as_ref().map(|w| w.path().to_path_buf());

    // Shut down scoring log writer (flush remaining entries).
    drop(sl_sender);
    if let Some(w) = sl_writer
        && let Err(e) = w.shutdown_checked()
    {
        anyhow::bail!("Failed to publish batch scoring evidence: {e}");
    }

    // Determine output paths.
    let csv_dir = state
        .config
        .output
        .csv_dir_path
        .as_deref()
        .map(std::path::PathBuf::from);
    let parquet_dir = state
        .config
        .output
        .parquet_dir_path
        .as_deref()
        .map(Path::new);
    let db_path = state.config.output.db_path.as_deref().map(Path::new);

    // The engine has completed publication; project decisions from final membership.
    let manifest = crate::output::OutputManifest::from_config(&state.config);
    let report = match crate::output::build::build_batch_run_outputs_with_sinks(
        state.store.as_ref(),
        &crossmap,
        &result,
        csv_dir.as_deref(),
        parquet_dir,
        db_path,
        &manifest,
        sl_path.as_deref(),
        None,
        crate::output::build::LegacyOutputPolicy::Replay,
        command_sinks(&state.config, cwd, run_id)?,
    ) {
        Ok(r) => r,
        Err(e) => {
            anyhow::bail!("Failed to build outputs: {}", e);
        }
    };

    save_crossmap(&crossmap, crossmap_path, &state.config)?;
    print_summary(
        report.match_count + report.review_count,
        &result.stats,
        &report,
        &crossmap,
        crossmap_path,
        csv_dir.as_deref(),
        parquet_dir,
        db_path,
        verbose,
    );
    Ok(())
}

/// SQLite-backed batch path for large datasets.
fn run_sqlite(
    cfg: crate::config::Config,
    dry_run: bool,
    verbose: bool,
    limit: Option<usize>,
    cwd: &Path,
    run_id: &str,
) -> anyhow::Result<()> {
    let Some(db_path_str) = cfg.batch.db_path.as_ref().cloned() else {
        anyhow::bail!("SQLite batch mode requires batch.db_path in config");
    };
    let db_path = Path::new(&db_path_str);

    // Never delete a pre-existing scratch path: validation is advisory,
    // while exclusive creation also protects against reuse after validation.
    if let Err(e) = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(db_path)
    {
        anyhow::bail!(
            "Cannot create new batch.db_path {}: {}",
            db_path.display(),
            e
        );
    }

    let _scratch = ScratchDatabase(db_path_str.clone());

    // Pool config: default read pool to num_cpus for Rayon parallelism
    let default_pool_size = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4);
    let pool_cfg = crate::store::sqlite::SqlitePoolConfig {
        writer_cache_kb: cfg.batch.sqlite_cache_mb.unwrap_or(64) * 1024,
        read_pool_size: cfg.batch.sqlite_read_pool_size.unwrap_or(default_pool_size),
        reader_cache_kb: cfg.batch.sqlite_pool_worker_cache_mb.unwrap_or(128) * 1024,
    };

    eprintln!(
        "SQLite batch mode: {} (readers: {}, cache: {}MB/reader)",
        db_path_str,
        pool_cfg.read_pool_size,
        pool_cfg.reader_cache_kb / 1024
    );

    let (sqlite_store, sqlite_crossmap, _writer) = match crate::store::sqlite::open_sqlite(
        db_path,
        &cfg.blocking,
        Some(pool_cfg),
        &cfg.required_fields_a,
        &cfg.required_fields_b,
    ) {
        Ok(r) => r,
        Err(e) => {
            anyhow::bail!("Failed to open SQLite: {}", e);
        }
    };

    let ingest = |side| -> anyhow::Result<usize> {
        let (dataset, fields) = if side == Side::A {
            (&cfg.datasets.a, &cfg.required_fields_a)
        } else {
            (&cfg.datasets.b, &cfg.required_fields_b)
        };
        if let Some(_source) = &dataset.source {
            #[cfg(feature = "connector-ipc")]
            {
                let mut source = crate::batch::connector::CommandSource::new(
                    _source.command.clone(),
                    cwd.to_owned(),
                    side,
                    run_id.to_owned(),
                );
                return Ok(sqlite_store.try_bulk_load_unique(side, |insert| {
                    crate::batch::io::ingest_source_chunks(
                        &mut source,
                        side,
                        &dataset.id_field,
                        |rows| insert(rows).map_err(|e| e.to_string()),
                    )
                    .map_err(|e| crate::error::DataError::Parse(e.to_string()))
                })?);
            }
            #[cfg(not(feature = "connector-ipc"))]
            anyhow::bail!("command connectors feature is disabled");
        }
        Ok(sqlite_store.try_bulk_load(side, |cb| {
            crate::data::try_stream_dataset(
                Path::new(&dataset.path),
                &dataset.id_field,
                fields,
                dataset.format.as_deref(),
                10_000,
                cb,
            )
        })?)
    };
    let a_count = ingest(Side::A)?;
    let b_count = ingest(Side::B)?;

    // Load crossmap
    let crossmap_path = cfg.cross_map.path.as_deref().unwrap_or("crossmap.csv");
    let mem_crossmap = load_crossmap(crossmap_path, &cfg)?;
    // Import into SqliteCrossMap
    for (a_id, b_id) in mem_crossmap.pairs() {
        if let Err(e) = sqlite_crossmap.add(&a_id, &b_id) {
            anyhow::bail!("Failed to import crossmap pair ({a_id}, {b_id}) into SQLite: {e}");
        }
    }
    if !mem_crossmap.is_empty() {
        eprintln!("Imported {} crossmap pairs into SQLite", mem_crossmap.len());
    }
    drop(mem_crossmap);
    let exclusions = load_exclusions(&cfg)?;

    // Dry-run
    if dry_run {
        print_dry_run(&cfg, a_count, b_count, &sqlite_crossmap, limit);
        return Ok(());
    }

    let store: Arc<dyn crate::store::RecordStore> = Arc::new(sqlite_store);

    // No embedding indices for SQLite batch (BM25-only first cut)
    let combined_index_a: Option<&dyn crate::vectordb::VectorDB> = None;
    let combined_index_b: Option<&dyn crate::vectordb::VectorDB> = None;

    // Use a unique run identity even without a match WAL.
    let (sl_sender, sl_writer) = if cfg.scoring_log.enabled {
        let evidence_dir = cfg
            .output
            .csv_dir_path
            .as_deref()
            .or(cfg.output.parquet_dir_path.as_deref())
            .map(Path::new)
            .or_else(|| {
                cfg.output
                    .db_path
                    .as_deref()
                    .and_then(|p| Path::new(p).parent())
                    .filter(|dir| !dir.as_os_str().is_empty())
            })
            .unwrap_or_else(|| Path::new("."));
        if let Err(e) = std::fs::create_dir_all(evidence_dir) {
            anyhow::bail!("Failed to create scoring evidence directory: {e}");
        }
        let identity = evidence_dir.join(format!(
            "{}.sqlite.{}.{}.ndjson",
            cfg.job.name,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        match crate::output::scoring_log::open_graph_scoring_log(
            &identity,
            cfg.scoring_log.compression != "none",
            &crate::output::OutputManifest::from_config(&cfg),
        ) {
            Ok((s, w)) => (Some(s), Some(w)),
            Err(e) => {
                anyhow::bail!("Failed to open scoring evidence: {e}");
            }
        }
    } else {
        (None, None)
    };
    let result = match crate::batch::run_batch(
        &cfg,
        store.as_ref(),
        combined_index_a,
        combined_index_b,
        &sqlite_crossmap,
        &exclusions,
        limit,
        false,
        None,
        sl_sender.as_ref(),
    ) {
        Ok(r) => r,
        Err(e) => {
            drop(sl_sender);
            drop(sl_writer);
            anyhow::bail!("Batch matching failed: {}", e);
        }
    };

    let sl_path = sl_writer.as_ref().map(|w| w.path().to_path_buf());
    drop(sl_sender);
    if let Some(writer) = sl_writer
        && let Err(e) = writer.shutdown_checked()
    {
        anyhow::bail!("Failed to publish scoring evidence: {e}");
    }
    // Honor only configured sinks; no implicit CSV output in the working directory.
    let csv_dir = cfg.output.csv_dir_path.as_deref().map(Path::new);
    let parquet_dir_sqlite = cfg.output.parquet_dir_path.as_deref().map(Path::new);
    let out_db_path = cfg.output.db_path.as_deref().map(Path::new);

    let manifest = crate::output::OutputManifest::from_config(&cfg);
    let direct_report = crate::output::build::build_batch_run_outputs_with_sinks(
        store.as_ref(),
        &sqlite_crossmap,
        &result,
        csv_dir,
        parquet_dir_sqlite,
        out_db_path,
        &manifest,
        sl_path.as_deref(),
        result.stats.assignment.is_none().then_some(&cfg),
        crate::output::build::LegacyOutputPolicy::Scratch,
        command_sinks(&cfg, cwd, run_id)?,
    )
    .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let save_cm = crate::crossmap::MemoryCrossMap::new();
    for (a_id, b_id) in sqlite_crossmap.pairs() {
        if let Err(e) = save_cm.add(&a_id, &b_id) {
            anyhow::bail!("Failed to collect SQLite crossmap: {e}");
        }
    }
    save_crossmap(&save_cm, crossmap_path, &cfg)?;
    // The legacy greedy CSV contains scored decisions, not protected-only links.
    let csv_rows = if cfg.batch.assignment.graph_mode().is_none() {
        result.matched.len() + result.review.len()
    } else {
        direct_report.match_count + direct_report.review_count
    };
    print_summary(
        csv_rows,
        &result.stats,
        &direct_report,
        &sqlite_crossmap,
        crossmap_path,
        csv_dir,
        parquet_dir_sqlite,
        out_db_path,
        verbose,
    );

    // The scratch guard was created before the connections and drops last.
    Ok(())
}

// ── Shared helpers ──────────────────────────────────────────────────────────

fn load_crossmap(
    path: &str,
    config: &crate::config::Config,
) -> anyhow::Result<crate::crossmap::MemoryCrossMap> {
    let load = if config.batch.assignment.graph_mode().is_some() {
        crate::crossmap::MemoryCrossMap::load_strict
    } else {
        crate::crossmap::MemoryCrossMap::load
    };
    match load(
        Path::new(path),
        &config.cross_map.a_id_field,
        &config.cross_map.b_id_field,
    ) {
        Ok(cm) => {
            if !cm.is_empty() {
                eprintln!("Loaded crossmap: {} existing pairs", cm.len());
            }
            Ok(cm)
        }
        Err(e) => {
            if config.batch.assignment.graph_mode().is_some() {
                anyhow::bail!("Failed to load protected crossmap: {e}");
            }
            eprintln!("Warning: failed to load crossmap ({}), starting fresh", e);
            Ok(crate::crossmap::MemoryCrossMap::new())
        }
    }
}

fn load_exclusions(
    config: &crate::config::Config,
) -> anyhow::Result<crate::matching::exclusions::Exclusions> {
    use crate::matching::exclusions::Exclusions;

    if let Some(ref p) = config.exclusions.path
        && !p.is_empty()
    {
        let load = if config.batch.assignment.graph_mode().is_some() {
            Exclusions::load_strict
        } else {
            Exclusions::load
        };
        match load(
            Path::new(p),
            &config.exclusions.a_id_field,
            &config.exclusions.b_id_field,
        ) {
            Ok(ex) => {
                if !ex.is_empty() {
                    eprintln!("Loaded exclusions: {} pairs", ex.len());
                }
                return Ok(ex);
            }
            Err(e) => {
                if config.batch.assignment.graph_mode().is_some() {
                    anyhow::bail!("Failed to load exclusions: {e}");
                }
                eprintln!("Warning: failed to load exclusions ({}), starting fresh", e);
            }
        }
    }
    Ok(Exclusions::new())
}

fn print_dry_run(
    config: &crate::config::Config,
    a_count: usize,
    b_count: usize,
    crossmap: &dyn CrossMapOps,
    limit: Option<usize>,
) {
    let effective = limit.map(|l| l.min(b_count)).unwrap_or(b_count);
    let skippable = crossmap.len().min(effective);

    println!("Dry run:");
    println!("  A records:       {}", a_count);
    println!("  B records:       {}", b_count);
    println!(
        "  Limit:           {}",
        limit.map(|l| l.to_string()).unwrap_or("none".into())
    );
    println!("  Already mapped:  {}", crossmap.len());
    println!("  Would process:   ~{}", effective - skippable);
    println!("  Output:");
    if let Some(ref dir) = config.output.csv_dir_path {
        println!("    csv_dir:   {}", dir);
    }
    if let Some(ref dir) = config.output.parquet_dir_path {
        println!("    parquet_dir: {}", dir);
    }
    if let Some(ref db) = config.output.db_path {
        println!("    db_path:   {}", db);
    }
}

fn save_crossmap(
    crossmap: &crate::crossmap::MemoryCrossMap,
    path: &str,
    config: &crate::config::Config,
) -> anyhow::Result<()> {
    if let Err(e) = crossmap.save(
        Path::new(path),
        &config.cross_map.a_id_field,
        &config.cross_map.b_id_field,
    ) {
        if config.batch.assignment.graph_mode().is_some() {
            anyhow::bail!("Failed to save crossmap: {e}");
        }
        eprintln!("Warning: failed to save crossmap: {}", e);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn print_summary(
    csv_rows: usize,
    stats: &crate::batch::BatchStats,
    report: &crate::output::BuildReport,
    crossmap: &dyn CrossMapOps,
    crossmap_path: &str,
    csv_dir: Option<&Path>,
    parquet_dir: Option<&Path>,
    db_path: Option<&Path>,
    verbose: bool,
) {
    println!();
    println!("Batch matching complete:");
    println!("  Total B records: {}", stats.total_b);
    println!("  Skipped (crossmap): {}", stats.skipped);
    println!("  Auto-matched: {}", stats.auto_matched);
    println!("  Review:       {}", stats.review_count);
    println!("  No match:     {}", stats.no_match);
    if let Some(assignment) = &stats.assignment {
        use crate::config::BatchAssignmentMode;
        let mode = match assignment.mode {
            BatchAssignmentMode::Approximate => "approximate",
            BatchAssignmentMode::Exact => "exact",
        };
        println!("  Batch assignment: graph ({mode})");
        println!(
            "  Groups: {} exact · {} approximate · largest: {} records",
            assignment.exact_groups, assignment.approximate_groups, assignment.largest_group
        );
        println!(
            "  Retained edges: {} · fixed pairs: {}",
            assignment.retained_edges, assignment.fixed_pairs
        );
        println!("  Graph solver time: {:.6}s", assignment.solve_secs);
        if assignment.upper_units == 0 {
            println!("  Result: no positive eligible score.");
        } else if assignment.objective_units == assignment.upper_units {
            println!("  Result: optimal over all retained eligible pairs.");
        } else if let Some(tenths) = assignment.guaranteed_tenths() {
            println!(
                "  Total score: at least {}.{}% of the best possible over retained eligible pairs.",
                tenths / 10,
                tenths % 10
            );
        }
    }
    let index_build_secs = stats.elapsed_secs - stats.scoring_elapsed_secs;
    if index_build_secs > 0.5 {
        if stats.assignment.is_some() {
            println!("  Setup and assignment: {:.1}s", index_build_secs);
        } else {
            println!("  Index build:  {:.1}s", index_build_secs);
        }
    }
    println!("  Scoring time: {:.1}s", stats.scoring_elapsed_secs);
    println!("  Total elapsed:{:.1}s", stats.elapsed_secs);
    if stats.scoring_elapsed_secs > 0.0 {
        let processed = stats.total_b - stats.skipped;
        println!(
            "  Throughput:   {:.0} records/sec",
            processed as f64 / stats.scoring_elapsed_secs
        );
    }
    println!();
    println!("Output files:");
    if let Some(dir) = csv_dir {
        println!(
            "  relationships: {} ({} rows)",
            dir.join("relationships.csv").display(),
            csv_rows,
        );
        println!(
            "  unmatched:     {} ({} rows)",
            dir.join("unmatched.csv").display(),
            report.no_match_count,
        );
    }
    if let Some(dir) = parquet_dir {
        println!(
            "  relationships: {} ({} rows)",
            dir.join("relationships.parquet").display(),
            report.match_count + report.review_count,
        );
        println!(
            "  unmatched:     {} ({} rows)",
            dir.join("unmatched.parquet").display(),
            report.no_match_count,
        );
    }
    if let Some(db) = db_path {
        println!("  database:      {}", db.display());
    }

    if verbose {
        println!();
        println!(
            "Crossmap: {} total pairs (saved to {})",
            crossmap.len(),
            crossmap_path
        );
    }
}

fn cleanup_sqlite(db_path: &str) {
    for suffix in &["", "-wal", "-shm"] {
        let p = format!("{}{}", db_path, suffix);
        let _ = std::fs::remove_file(&p);
    }
}

struct ScratchDatabase(String);
impl Drop for ScratchDatabase {
    fn drop(&mut self) {
        cleanup_sqlite(&self.0);
    }
}

fn command_sinks(
    cfg: &crate::config::Config,
    cwd: &Path,
    run_id: &str,
) -> anyhow::Result<Vec<Box<dyn crate::batch::io::BatchSink>>> {
    #[cfg(feature = "connector-ipc")]
    {
        let mut sinks: Vec<Box<dyn crate::batch::io::BatchSink>> = Vec::new();
        for (index, sink) in cfg.output.sinks.iter().enumerate() {
            sinks.push(Box::new(
                crate::batch::connector::CommandSink::new(
                    sink.command.clone(),
                    cwd.to_owned(),
                    sink.dataset.into(),
                    run_id.to_owned(),
                )
                .at_index(index),
            ));
        }
        Ok(sinks)
    }
    #[cfg(not(feature = "connector-ipc"))]
    {
        let _ = (cwd, run_id);
        anyhow::ensure!(
            cfg.output.sinks.is_empty(),
            "command connectors feature is disabled"
        );
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod connector_runner_tests {
    use super::*;

    #[test]
    fn dry_run_never_launches_commands_or_creates_scratch() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let yaml = r#"
job: { name: dry }
thresholds: { auto_match: 0.9, review_floor: 0.5 }
datasets:
  a: { source: { command: [definitely-not-an-executable] }, id_field: id }
  b: { source: { command: [definitely-not-an-executable] }, id_field: id }
output:
  sinks:
    - { dataset: relationships, command: [definitely-not-an-executable] }
blocking: { enabled: false }
match_fields:
  - { field_a: name, field_b: name, method: fuzzy, weight: 1.0 }
"#;
        for scratch in [None, Some("scratch.db".to_owned())] {
            let mut cfg: crate::config::Config = serde_yaml::from_str(yaml)?;
            cfg.batch.db_path = scratch;
            run_file_batch_at(cfg, true, false, None, dir.path())?;
        }
        assert_eq!(
            std::fs::read_dir(dir.path())?.count(),
            0,
            "dry run must not launch commands or create scratch/output files"
        );
        Ok(())
    }
}
