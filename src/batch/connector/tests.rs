//! Small generated empty/adversarial executable fixtures.
use std::sync::Arc;

use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};

use super::CommandSource;
use crate::batch::io::BatchSource;
use crate::models::Side;

fn empty_stream() -> Vec<u8> {
    let mut bytes = Vec::new();
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
    let mut writer = StreamWriter::try_new(&mut bytes, &schema).expect("fixture schema");
    writer.finish().expect("fixture EOS");
    drop(writer);
    bytes
}
#[cfg(unix)]
fn source(bytes: &[u8], code: i32, flood: bool) -> CommandSource {
    let literal = bytes
        .iter()
        .map(|b| format!("\\{b:03o}"))
        .collect::<String>();
    let script = format!(
        "{} printf '{literal}'; exit {code}",
        if flood {
            "head -c 100000 /dev/zero >&2;"
        } else {
            ""
        }
    );
    CommandSource::new(
        vec!["/bin/sh".into(), "-c".into(), script],
        std::env::temp_dir(),
        Side::A,
        "test".into(),
    )
}
#[test]
#[cfg(unix)]
fn empty_and_nonzero_after_eos() {
    for code in [0, 7] {
        let mut source = source(&empty_stream(), code, true);
        assert_eq!(source.open().expect("schema"), ["id"]);
        assert_eq!(
            source.next_batch().is_ok(),
            code == 0,
            "exit must be checked"
        );
        source.close().expect("cleanup");
    }
}
#[test]
#[cfg(unix)]
fn rejects_truncation_and_oversize_before_allocation() {
    let mut truncated = empty_stream();
    truncated.truncate(truncated.len() - 8);
    let mut source = source(&truncated, 0, false);
    source.open().expect("schema survives");
    assert!(
        source.next_batch().is_err(),
        "EOF without EOS is not success"
    );
    let mut hostile = source::oversized();
    assert!(hostile.open().is_err(), "declared metadata must be bounded");
}
#[test]
#[cfg(unix)]
fn sink_empty_and_nullable_roundtrip() {
    use super::CommandSink;
    use crate::batch::io::{BatchRows, BatchSink, Dataset, RelationshipRow};
    for populated in [false, true] {
        let dir = tempfile::tempdir().expect("fixture directory");
        let mut sink = CommandSink::new(
            vec!["/bin/sh".into(), "-c".into(), "cat > stream.arrow".into()],
            dir.path().to_owned(),
            Dataset::Relationships,
            "test".into(),
        );
        sink.begin(&[Dataset::Relationships]).expect("begin");
        if populated {
            sink.write_batch(BatchRows::Relationships(&[RelationshipRow {
                a_id: "a".into(),
                b_id: "b".into(),
                score: None,
                rank: Some(1),
                relationship_type: "accepted".into(),
                reason: None,
            }]))
            .expect("write");
        }
        sink.finish().expect("finish");
        let file = std::fs::File::open(dir.path().join("stream.arrow")).expect("fixture stream");
        let mut reader =
            arrow_ipc::reader::StreamReader::try_new(file, None).expect("valid schema");
        if populated {
            use arrow_array::Array;
            let batch = reader.next().expect("batch").expect("valid batch");
            assert!(batch.column(2).is_null(0), "null score retained");
            assert_eq!(batch.num_rows(), 1, "one row");
        }
        assert!(reader.next().is_none(), "normal EOS");
    }
}
#[cfg(unix)]
mod source {
    use super::*;
    pub fn oversized() -> CommandSource {
        let mut bytes = vec![255; 4];
        bytes.extend(u32::MAX.to_le_bytes());
        super::source(&bytes, 0, false)
    }
}
