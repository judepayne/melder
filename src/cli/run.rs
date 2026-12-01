//! `meld run` command.

use std::path::Path;
use std::process;

/// Run a batch matching job.
pub fn cmd_run(config_path: &Path, dry_run: bool, verbose: bool, limit: Option<usize>) {
    // 1. Load and validate config
    let cfg = super::load_config_or_exit(config_path);

    if verbose {
        eprintln!("Job: {} ({})", cfg.job.name, cfg.job.description);
        eprintln!(
            "Datasets: A={} B={}",
            cfg.datasets.a.path, cfg.datasets.b.path
        );
        eprintln!(
            "Thresholds: auto_match={}, review_floor={}",
            cfg.thresholds.auto_match, cfg.thresholds.review_floor
        );
    }

    if let Err(error) = crate::batch::files::run_file_batch(cfg, dry_run, verbose, limit) {
        eprintln!("Batch job failed: {error}");
        process::exit(1);
    }
}
