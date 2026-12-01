//! Batch matching engine: process all B records against A pool.

pub mod assignment;
#[cfg(feature = "connector-ipc")]
pub mod connector;
pub mod engine;
pub mod files;
pub mod io;
pub mod native;
pub mod writer;

pub use crate::config::BatchJob;
pub(crate) use engine::RecordOutcome;
pub use engine::{BatchResult, BatchStats, run_batch};
pub use native::{BatchError, BatchReport, run_batch_with_io};
pub use writer::{write_results_csv, write_unmatched_csv};
