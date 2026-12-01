//! Optional bounded v1 Arrow IPC executable adapters.
mod process;
#[cfg(test)]
mod tests;
mod wire;

pub use wire::{CommandSink, CommandSource};
