//! Real CLI coverage for mixed file/command batches and static preflight.
#![cfg(all(feature = "connector-ipc", unix))]

use std::{fs, process::Command, sync::Arc};

use arrow_array::{RecordBatch, StringArray};
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};
use serde_json::json;

#[test]
fn mixed_command_cli_outcomes() -> anyhow::Result<()> {
    for sqlite in [false, true] {
        for outcome in [
            "success",
            "duplicate",
            "failure",
            "cwd_failure",
            "sink_failure",
        ] {
            let dir = tempfile::tempdir()?;
            let root = dir.path();
            let launch_dir = root.join("caller");
            fs::create_dir(&launch_dir)?;
            fs::write(launch_dir.join("a.csv"), "id,name\na,Acme\n")?;
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Utf8, false),
                Field::new("name", DataType::Utf8, false),
            ]));
            let ids = if outcome == "duplicate" {
                vec!["b", "b"]
            } else {
                vec!["b"]
            };
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from(ids.clone())),
                    Arc::new(StringArray::from(vec!["Acme"; ids.len()])),
                ],
            )?;
            let mut bytes = Vec::new();
            {
                let mut writer = StreamWriter::try_new(&mut bytes, &schema)?;
                writer.write(&batch)?;
                writer.finish()?;
            }
            fs::write(root.join("source.arrow"), bytes)?;
            let source = if outcome == "failure" {
                json!(["/bin/sh", "-c", "cat source.arrow; exit 7"])
            } else {
                json!(["/bin/cat", "source.arrow"])
            };
            let mut config = json!({
                "job": {"name": "mixed"},
                "datasets": {
                    "a": {"path": "a.csv", "id_field": "id"},
                    "b": {"source": {"command": source}, "id_field": "id"}
                },
                "cross_map": {"backend": "local", "path": root.join("crossmap.csv"), "a_id_field": "aid", "b_id_field": "bid"},
                "vector_backend": "flat",
                "embeddings": {"remote_encoder_cmd": format!("python3 '{}' --vector-dim 16", std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/stub_encoder.py").display()), "a_cache_dir": root.join("cache-a"), "b_cache_dir": root.join("cache-b")},
                "performance": {"encoder_pool_size": 1},
                "blocking": {"enabled": false},
                "match_fields": [{"field_a": "name", "field_b": "name", "method": "fuzzy", "weight": 1.0}],
                "thresholds": {"auto_match": 0.9, "review_floor": 0.5},
                "output": {"csv_dir_path": root.join("out"), "db_path": root.join("output.db")},
                "batch": {}
            });
            if outcome == "cwd_failure" {
                config["datasets"]["b"]["source"]["command"] = json!(["/bin/cat", "missing.arrow"]);
            }
            if outcome == "sink_failure" {
                config["output"]["sinks"] = json!([{"dataset": "relationships", "command": ["/bin/sh", "-c", "cat >/dev/null; exit 9"]}]);
            }
            if sqlite {
                config["batch"]["db_path"] = json!(root.join("scratch.db"));
            }
            let path = root.join("config.yaml");
            fs::write(&path, serde_yaml::to_string(&config)?)?;
            // Launch outside the config directory: only the connector resolves its cwd there.
            let invoke = |sub: &str, extra: &[&str]| {
                Command::new(env!("CARGO_BIN_EXE_meld"))
                    .current_dir(&launch_dir)
                    .arg(sub)
                    .arg("--config")
                    .arg(&path)
                    .args(extra)
                    .output()
            };
            for (sub, args) in [("validate", vec![]), ("run", vec!["--dry-run"])] {
                let output = invoke(sub, &args)?;
                assert!(
                    output.status.success(),
                    "static preflight {sub}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(
                    !root.join("scratch.db").exists(),
                    "preflight created scratch"
                );
            }
            let output = invoke("run", &[])?;
            assert_eq!(
                output.status.success(),
                outcome == "success",
                "sqlite={sqlite} outcome={outcome}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(!root.join("scratch.db").exists(), "scratch must be cleaned");
            if outcome == "success" {
                // A prior successful run must not make command output look fresh.
                fs::write(root.join("source.arrow"), b"stale/invalid replacement")?;
                let rerun = invoke("run", &[])?;
                assert!(
                    !rerun.status.success(),
                    "changed command output must be reread, sqlite={sqlite}"
                );
                assert!(
                    !root.join("scratch.db").exists(),
                    "failed rerun cleans scratch"
                );
            }
        }
    }
    Ok(())
}
