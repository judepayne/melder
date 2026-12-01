//! `meld run` command.

use std::path::Path;
use std::process;

/// Run a batch matching job.
pub fn cmd_run(config_path: &Path, dry_run: bool, verbose: bool, limit: Option<usize>) {
    // 1. Load and validate config
    let cfg = super::load_batch_config_or_exit(config_path);

    if verbose {
        eprintln!("Job: {} ({})", cfg.job.name, cfg.job.description);
        eprintln!(
            "Datasets: A={} B={}",
            cfg.datasets.a.binding_label(),
            cfg.datasets.b.binding_label()
        );
        eprintln!(
            "Thresholds: auto_match={}, review_floor={}",
            cfg.thresholds.auto_match, cfg.thresholds.review_floor
        );
    }

    let config_dir = config_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if let Err(error) =
        crate::batch::files::run_file_batch_at(cfg, dry_run, verbose, limit, config_dir)
    {
        eprintln!("Batch job failed: {error}");
        process::exit(1);
    }
}
