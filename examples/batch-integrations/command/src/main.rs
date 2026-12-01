//! Generic compiled source: re-encode a local Arrow IPC stream on stdout.
use std::{env, error::Error, fs::File, io};

use arrow_ipc::{reader::StreamReader, writer::StreamWriter};

fn main() -> Result<(), Box<dyn Error>> {
    if env::var("MELDER_IO_VERSION")?.as_str() != "1"
        || env::var("MELDER_IO_ROLE")?.as_str() != "source"
        || !matches!(env::var("MELDER_IO_DATASET")?.as_str(), "a" | "b")
        || env::var("MELDER_IO_RUN_ID")?.is_empty()
    {
        return Err("invalid protocol environment".into());
    }
    let path = env::args_os().nth(1).ok_or("usage: command INPUT.arrow")?;
    let reader = StreamReader::try_new(File::open(path)?, None)?;
    let stdout = io::stdout();
    let mut writer = StreamWriter::try_new(stdout.lock(), &reader.schema())?;
    for batch in reader {
        let batch = batch?;
        if batch.num_rows() > 4096 || batch.get_array_memory_size() > 16 * 1024 * 1024 {
            return Err("batch exceeds example bounds".into());
        }
        writer.write(&batch)?;
    }
    writer.finish()?;
    Ok(())
}
