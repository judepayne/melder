//! Strict modern, uncompressed IPC framing and typed native conversion.
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray, UInt8Array,
};
use arrow_ipc::{MessageHeader, reader::StreamReader, writer::StreamWriter};
use arrow_schema::{DataType, Field, Schema};

use super::process::Process;
use crate::batch::io::{BatchRows, BatchSink, BatchSource, Dataset};
use crate::models::{Record, Side};

const EOS: [u8; 8] = [255, 255, 255, 255, 0, 0, 0, 0];
const LIMIT: usize = 16 * 1024 * 1024;
fn frame(p: &mut Process) -> Result<Option<Vec<u8>>, String> {
    let mut prefix = [0; 8];
    p.read(&mut prefix)?;
    if prefix[..4] != [255; 4] {
        return Err("modern IPC continuation required".into());
    }
    let n = u32::from_le_bytes(prefix[4..].try_into().map_err(|_| "IPC prefix")?) as usize;
    if n == 0 {
        return Ok(None);
    }
    if n > 1024 * 1024 || !n.is_multiple_of(8) {
        return Err("IPC metadata limit/alignment".into());
    }
    let mut metadata = vec![0; n];
    p.read(&mut metadata)?;
    let message = arrow_ipc::root_as_message(&metadata).map_err(|_| "invalid IPC metadata")?;
    let body = usize::try_from(message.bodyLength()).map_err(|_| "negative IPC body")?;
    if body > LIMIT {
        return Err("IPC body limit".into());
    }
    match message.header_type() {
        MessageHeader::Schema => {
            if body != 0 {
                return Err("schema body forbidden".into());
            }
            let schema = message.header_as_schema().ok_or("missing schema")?;
            if schema
                .fields()
                .is_some_and(|fields| fields.iter().any(|f| f.dictionary().is_some()))
            {
                return Err("dictionary forbidden".into());
            }
        }
        MessageHeader::RecordBatch => {
            let b = message.header_as_record_batch().ok_or("missing batch")?;
            if b.length() < 0 || b.length() > 4096 || b.compression().is_some() {
                return Err("IPC rows/compression forbidden".into());
            }
        }
        _ => return Err("unsupported IPC message".into()),
    }
    let mut result = Vec::with_capacity(8 + n + body);
    result.extend(prefix);
    result.extend(metadata);
    let start = result.len();
    result.resize(start + body, 0);
    p.read(&mut result[start..])?;
    Ok(Some(result))
}

/// One child per lazily opened source, using named UTF-8 columns.
pub struct CommandSource {
    argv: Vec<String>,
    cwd: PathBuf,
    side: Side,
    run: String,
    process: Option<Process>,
    schema: Vec<u8>,
    names: Vec<String>,
    done: bool,
}
impl CommandSource {
    /// Construct without launching executable code.
    pub fn new(argv: Vec<String>, cwd: PathBuf, side: Side, run_id: String) -> Self {
        Self {
            argv,
            cwd,
            side,
            run: run_id,
            process: None,
            schema: Vec::new(),
            names: Vec::new(),
            done: false,
        }
    }
}
impl BatchSource for CommandSource {
    fn name(&self) -> &str {
        "command source"
    }
    fn open(&mut self) -> Result<Vec<String>, String> {
        if self.process.is_some() || self.done {
            return Err("source is one-shot".into());
        }
        self.process = Some(Process::spawn(
            &self.argv,
            &self.cwd,
            "source",
            if self.side == Side::A { "a" } else { "b" },
            &self.run,
        )?);
        self.schema =
            frame(self.process.as_mut().ok_or("source closed")?)?.ok_or("missing schema")?;
        let mut bytes = self.schema.clone();
        bytes.extend(EOS);
        let reader =
            StreamReader::try_new(Cursor::new(bytes), None).map_err(|_| "invalid source schema")?;
        if reader
            .schema()
            .fields()
            .iter()
            .any(|f| f.data_type() != &DataType::Utf8)
        {
            return Err("source requires UTF8 columns".into());
        }
        self.names = reader
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        let unique: std::collections::HashSet<_> = self.names.iter().collect();
        if unique.len() != self.names.len() {
            return Err("duplicate source columns".into());
        }
        Ok(self.names.clone())
    }
    fn next_batch(&mut self) -> Result<Option<Vec<Record>>, String> {
        if self.done {
            return Ok(None);
        }
        let p = self.process.as_mut().ok_or("source not opened")?;
        let Some(batch) = frame(p)? else {
            p.finish(true)?;
            self.done = true;
            return Ok(None);
        };
        let mut bytes = self.schema.clone();
        bytes.extend(batch);
        bytes.extend(EOS);
        let mut reader =
            StreamReader::try_new(Cursor::new(bytes), None).map_err(|_| "invalid IPC stream")?;
        let batch = reader
            .next()
            .ok_or("missing record batch")?
            .map_err(|_| "invalid record batch")?;
        let name_bytes = self.names.iter().map(String::len).sum::<usize>();
        let mut expanded = name_bytes
            .checked_mul(batch.num_rows())
            .ok_or("source size overflow")?;
        for column in batch.columns() {
            let strings = column
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or("UTF8 required")?;
            expanded = expanded
                .checked_add(strings.value_data().len())
                .ok_or("source size overflow")?;
        }
        if expanded > LIMIT {
            return Err("expanded source batch limit".into());
        }
        let mut rows = vec![Record::new(); batch.num_rows()];
        for (name, column) in self.names.iter().zip(batch.columns()) {
            let strings = column
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or("UTF8 required")?;
            for (i, row) in rows.iter_mut().enumerate() {
                row.insert(
                    name.clone(),
                    if strings.is_null(i) {
                        String::new()
                    } else {
                        strings.value(i).to_owned()
                    },
                );
            }
        }
        Ok(Some(rows))
    }
    fn close(&mut self) -> Result<(), String> {
        self.process.take();
        self.done = true;
        Ok(())
    }
}

fn dataset_name(d: Dataset) -> &'static str {
    match d {
        Dataset::Relationships => "relationships",
        Dataset::Unmatched => "unmatched",
        Dataset::CandidateEdges => "candidate_edges",
        Dataset::FieldScores => "field_scores",
    }
}
fn schema(d: Dataset) -> Schema {
    use DataType::*;
    let fields = match d {
        Dataset::Relationships => vec![
            ("a_id", Utf8, false),
            ("b_id", Utf8, false),
            ("score", Float64, true),
            ("rank", UInt8, true),
            ("relationship_type", Utf8, false),
            ("reason", Utf8, true),
        ],
        Dataset::Unmatched => vec![
            ("side", Utf8, false),
            ("id", Utf8, false),
            ("best_id", Utf8, true),
            ("best_score", Float64, true),
        ],
        Dataset::CandidateEdges => vec![
            ("a_id", Utf8, false),
            ("b_id", Utf8, false),
            ("rank", Int64, false),
            ("score", Float64, false),
        ],
        Dataset::FieldScores => vec![
            ("a_id", Utf8, false),
            ("b_id", Utf8, false),
            ("field_a", Utf8, false),
            ("field_b", Utf8, false),
            ("method", Utf8, false),
            ("score", Float64, false),
            ("weight", Float64, false),
        ],
    };
    Schema::new(
        fields
            .into_iter()
            .map(|(n, t, b)| Field::new(n, t, b))
            .collect::<Vec<_>>(),
    )
}
fn columns(rows: BatchRows<'_>) -> Vec<ArrayRef> {
    macro_rules! strings {
        ($r:ident,$f:ident) => {
            Arc::new(StringArray::from(
                $r.iter().map(|v| v.$f.as_str()).collect::<Vec<_>>(),
            )) as ArrayRef
        };
    }
    macro_rules! nums {
        ($r:ident,$f:ident,$t:ident) => {
            Arc::new($t::from($r.iter().map(|v| v.$f).collect::<Vec<_>>())) as ArrayRef
        };
    }
    macro_rules! opts {
        ($r:ident,$f:ident) => {
            Arc::new(StringArray::from(
                $r.iter().map(|v| v.$f.as_deref()).collect::<Vec<_>>(),
            )) as ArrayRef
        };
    }
    match rows {
        BatchRows::Relationships(r) => vec![
            strings!(r, a_id),
            strings!(r, b_id),
            nums!(r, score, Float64Array),
            nums!(r, rank, UInt8Array),
            strings!(r, relationship_type),
            opts!(r, reason),
        ],
        BatchRows::Unmatched(r) => vec![
            Arc::new(StringArray::from(
                r.iter()
                    .map(|v| if v.side == Side::A { "a" } else { "b" })
                    .collect::<Vec<_>>(),
            )),
            strings!(r, id),
            opts!(r, best_id),
            nums!(r, best_score, Float64Array),
        ],
        BatchRows::CandidateEdges(r) => vec![
            strings!(r, a_id),
            strings!(r, b_id),
            nums!(r, rank, Int64Array),
            nums!(r, score, Float64Array),
        ],
        BatchRows::FieldScores(r) => vec![
            strings!(r, a_id),
            strings!(r, b_id),
            strings!(r, field_a),
            strings!(r, field_b),
            strings!(r, method),
            nums!(r, score, Float64Array),
            nums!(r, weight, Float64Array),
        ],
    }
}
/// One child per output subscription; abort closes without a success terminator.
pub struct CommandSink {
    argv: Vec<String>,
    cwd: PathBuf,
    dataset: Dataset,
    label: String,
    run: String,
    process: Option<Process>,
    begun: bool,
}
impl CommandSink {
    /// Construct without spawning a child.
    pub fn new(argv: Vec<String>, cwd: PathBuf, dataset: Dataset, run_id: String) -> Self {
        Self {
            argv,
            cwd,
            dataset,
            label: format!("command sink ({dataset:?})"),
            run: run_id,
            process: None,
            begun: false,
        }
    }
}
impl CommandSink {
    pub(crate) fn at_index(mut self, index: usize) -> Self {
        self.label = format!("output.sinks[{index}] ({:?})", self.dataset);
        self
    }
}
impl BatchSink for CommandSink {
    fn name(&self) -> &str {
        &self.label
    }
    fn subscriptions(&self) -> Vec<Dataset> {
        vec![self.dataset]
    }
    fn begin(&mut self, datasets: &[Dataset]) -> Result<(), String> {
        if self.begun || datasets != [self.dataset] {
            return Err("invalid sink lifecycle/subscription".into());
        }
        self.begun = true;
        self.process = Some(Process::spawn(
            &self.argv,
            &self.cwd,
            "sink",
            dataset_name(self.dataset),
            &self.run,
        )?);
        let mut bytes = Vec::new();
        {
            StreamWriter::try_new(&mut bytes, &schema(self.dataset))
                .map_err(|_| "IPC schema write")?;
        }
        self.process.as_mut().ok_or("sink closed")?.write(&bytes)
    }
    fn write_batch(&mut self, rows: BatchRows<'_>) -> Result<(), String> {
        if rows.dataset() != self.dataset {
            return Err("sink dataset mismatch".into());
        }
        let (count, bytes) = match rows {
            BatchRows::Relationships(r) => (
                r.len(),
                r.iter()
                    .map(|v| {
                        v.a_id.len()
                            + v.b_id.len()
                            + v.relationship_type.len()
                            + v.reason.as_ref().map_or(0, String::len)
                    })
                    .sum::<usize>(),
            ),
            BatchRows::Unmatched(r) => (
                r.len(),
                r.iter()
                    .map(|v| v.id.len() + v.best_id.as_ref().map_or(0, String::len))
                    .sum::<usize>(),
            ),
            BatchRows::CandidateEdges(r) => (
                r.len(),
                r.iter().map(|v| v.a_id.len() + v.b_id.len()).sum::<usize>(),
            ),
            BatchRows::FieldScores(r) => (
                r.len(),
                r.iter()
                    .map(|v| {
                        v.a_id.len()
                            + v.b_id.len()
                            + v.field_a.len()
                            + v.field_b.len()
                            + v.method.len()
                    })
                    .sum::<usize>(),
            ),
        };
        if count > 4096 || bytes > LIMIT {
            return Err("sink batch limit".into());
        }
        let batch = RecordBatch::try_new(Arc::new(schema(self.dataset)), columns(rows))
            .map_err(|_| "invalid sink batch")?;
        if batch.num_rows() > 4096 || batch.get_array_memory_size() > LIMIT {
            return Err("sink batch limit".into());
        }
        let mut bytes = Vec::new();
        {
            let mut writer = StreamWriter::try_new(&mut bytes, batch.schema().as_ref())
                .map_err(|_| "IPC writer")?;
            writer.write(&batch).map_err(|_| "IPC write")?;
        }
        let n = u32::from_le_bytes(bytes[4..8].try_into().map_err(|_| "IPC prefix")?) as usize;
        self.process
            .as_mut()
            .ok_or("sink not begun")?
            .write(&bytes[8 + n..])
    }
    fn finish(&mut self) -> Result<(), String> {
        let p = self.process.as_mut().ok_or("sink not begun")?;
        p.write(&EOS)?;
        p.finish(false)?;
        self.process.take();
        Ok(())
    }
    fn abort(&mut self) -> Result<(), String> {
        self.process.take();
        Ok(())
    }
}
