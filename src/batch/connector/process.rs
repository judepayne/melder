//! Deadline-controlled child ownership; diagnostic pipes never block delivery.
use std::collections::VecDeque;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::runtime::Runtime;

pub(super) const DEADLINE: Duration = Duration::from_secs(30);
const TAIL_LIMIT: usize = 8192;
pub(super) struct Process {
    runtime: Runtime,
    child: Child,
    input: Option<ChildStdin>,
    output: Option<ChildStdout>,
    stderr: Arc<Mutex<VecDeque<u8>>>,
    deadline: Duration,
}
impl Process {
    pub fn spawn(
        argv: &[String],
        cwd: &Path,
        role: &str,
        dataset: &str,
        run: &str,
    ) -> Result<Self, String> {
        let (program, args) = argv.split_first().ok_or("empty connector argv")?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|_| "connector runtime failed")?;
        let _guard = runtime.enter();
        // Windows does not use the child's current_dir to find a relative executable.
        // Resolve explicit paths ourselves; bare names must still use PATH lookup.
        let executable = Path::new(program);
        let executable = if executable.is_relative()
            && executable
                .parent()
                .is_some_and(|p| !p.as_os_str().is_empty())
        {
            std::path::absolute(cwd)
                .map_err(|_| "invalid connector directory")?
                .join(executable)
        } else {
            executable.to_owned()
        };
        let mut child = Command::new(executable)
            .args(args)
            .current_dir(cwd)
            .env("MELDER_IO_VERSION", "1")
            .env("MELDER_IO_ROLE", role)
            .env("MELDER_IO_DATASET", dataset)
            .env("MELDER_IO_RUN_ID", run)
            .stdin(if role == "sink" {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| "connector spawn failed")?;
        let stderr = Arc::new(Mutex::new(VecDeque::with_capacity(TAIL_LIMIT)));
        if let Some(mut pipe) = child.stderr.take() {
            let tail = Arc::clone(&stderr);
            runtime.spawn(async move {
                let mut buf = [0; TAIL_LIMIT];
                while let Ok(n) = pipe.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let mut tail = tail.lock().unwrap_or_else(|e| e.into_inner());
                    let remove = (tail.len() + n).saturating_sub(TAIL_LIMIT);
                    tail.drain(..remove);
                    tail.extend(&buf[..n]);
                }
            });
        }
        let mut output = child.stdout.take();
        if role == "sink"
            && let Some(mut stdout) = output.take()
        {
            runtime.spawn(async move {
                let mut buf = [0; 8192];
                while let Ok(n) = stdout.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                }
            });
        }
        let input = child.stdin.take();
        drop(_guard);
        Ok(Self {
            runtime,
            child,
            input,
            output,
            stderr,
            deadline: DEADLINE,
        })
    }
    // Never include executable output, argv, or environment in returned errors.
    fn failure(&mut self, error: String) -> String {
        self.cancel();
        let n = self.stderr.lock().unwrap_or_else(|e| e.into_inner()).len();
        format!("{error}; stderr tail: {n} bytes withheld")
    }
    fn cancel(&mut self) {
        self.input.take();
        self.output.take();
        let _ = self.child.start_kill();
        let _ = self.runtime.block_on(async {
            tokio::time::timeout(Duration::from_secs(2), self.child.wait()).await
        });
    }
    pub fn read(&mut self, bytes: &mut [u8]) -> Result<(), String> {
        let pipe = self.output.as_mut().ok_or("source pipe closed")?;
        let result = self.runtime.block_on(async {
            tokio::time::timeout(self.deadline, pipe.read_exact(bytes))
                .await
                .map_err(|_| "connector read deadline")?
                .map_err(|_| "truncated connector stream")?;
            Ok(())
        });
        result.map_err(|e: &str| self.failure(e.into()))
    }
    pub fn write(&mut self, bytes: &[u8]) -> Result<(), String> {
        let pipe = self.input.as_mut().ok_or("sink pipe closed")?;
        let result = self.runtime.block_on(async {
            tokio::time::timeout(self.deadline, pipe.write_all(bytes))
                .await
                .map_err(|_| "connector write deadline")?
                .map_err(|_| "connector write failed")
        });
        result.map_err(|e| self.failure(e.into()))
    }
    pub fn finish(&mut self, source: bool) -> Result<(), String> {
        self.input.take();
        let result = self.runtime.block_on(async {
            if source {
                let mut byte = [0];
                let n = tokio::time::timeout(
                    self.deadline,
                    self.output.as_mut().ok_or("source closed")?.read(&mut byte),
                )
                .await
                .map_err(|_| "connector EOF deadline")?
                .map_err(|_| "connector EOF failure")?;
                if n != 0 {
                    return Err("bytes after IPC EOS".into());
                }
            }
            let status = tokio::time::timeout(self.deadline, self.child.wait())
                .await
                .map_err(|_| "connector exit deadline")?
                .map_err(|_| "connector wait failed")?;
            if status.success() {
                Ok(())
            } else {
                Err(format!("connector exited unsuccessfully ({status})"))
            }
        });
        result.map_err(|e| self.failure(e))
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::time::Instant;

    use super::*;

    fn make_process(script: &str, role: &str) -> Process {
        let mut p = Process::spawn(
            &["/bin/sh".into(), "-c".into(), script.into()],
            &std::env::temp_dir(),
            role,
            "a",
            "test",
        )
        .expect("fixture child");
        p.deadline = Duration::from_millis(100);
        p
    }

    #[test]
    fn stalled_read_and_blocked_write_cancel_and_reap() {
        for role in ["source", "sink"] {
            let mut p = make_process("exec sleep 30", role);
            let start = Instant::now();
            let error = if role == "source" {
                p.read(&mut [0]).expect_err("stalled read")
            } else {
                p.write(&vec![0; 4 * 1024 * 1024])
                    .expect_err("blocked write")
            };
            assert!(error.contains("deadline"), "{error}");
            assert!(start.elapsed() < Duration::from_secs(3), "bounded cleanup");
            assert!(p.child.id().is_none(), "immediate child reaped on failure");
        }
    }

    #[test]
    fn flood_unused_pipes_and_redact_bounded_tail() {
        let mut p = make_process(
            "head -c 100000 /dev/zero; head -c 100000 /dev/zero >&2; printf secret-token >&2; exit 7",
            "sink",
        );
        p.deadline = Duration::from_secs(3);
        let error = p.finish(false).expect_err("nonzero exit");
        assert!(error.contains("unsuccessfully"), "{error}");
        assert!(!error.contains("secret-token"), "stderr is never echoed");
        let tail = p.stderr.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(tail.len(), TAIL_LIMIT, "bounded tail despite flood");
        assert!(
            tail.iter()
                .copied()
                .collect::<Vec<_>>()
                .ends_with(b"secret-token")
        );
    }

    #[test]
    fn eof_exit_and_trailing_bytes_are_distinct() {
        for (script, expected) in [
            ("printf x", "bytes after IPC EOS"),
            ("exec 1>&-; exec sleep 30", "exit deadline"),
            ("exec sleep 30", "EOF deadline"),
            ("exit 9", "unsuccessfully"),
        ] {
            let mut p = make_process(script, "source");
            let error = p.finish(true).expect_err("invalid completion");
            assert!(error.contains(expected), "{error}");
            assert!(p.child.id().is_none(), "failed child reaped");
        }
        make_process("exit 0", "source")
            .finish(true)
            .expect("real EOF and successful exit");
    }

    #[test]
    fn inherited_pipes_do_not_extend_deadlines() {
        // The descendant exits independently; do not leave a long-lived fixture behind.
        let mut p = make_process("sleep 0.5 & exit 0", "source");
        let start = Instant::now();
        assert!(
            p.finish(true)
                .expect_err("inherited stdout")
                .contains("EOF deadline")
        );
        drop(p);
        assert!(
            start.elapsed() < Duration::from_millis(450),
            "no wait for descendants"
        );
    }

    #[test]
    fn source_stdin_is_eof_and_drop_reaps_child() {
        let mut p = make_process("read value && exit 9; printf x", "source");
        let mut byte = [0];
        p.read(&mut byte).expect("source stdin cannot block");
        assert_eq!(byte, [b'x'], "source sees immediate stdin EOF");
        p.finish(true).expect("successful source exit");

        let p = make_process("exec sleep 30", "sink");
        let pid = p.child.id().expect("running child");
        let start = Instant::now();
        drop(p);
        assert!(start.elapsed() < Duration::from_secs(3), "bounded drop");
        let status = std::process::Command::new("/bin/kill")
            .args(["-0", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("probe child PID");
        assert!(!status.success(), "drop must not leave an immediate child");
    }

    #[test]
    fn cancellation_closes_stdin_without_eos() {
        let dir = tempfile::tempdir().expect("fixture directory");
        let mut p = Process::spawn(
            &["/bin/sh".into(), "-c".into(), "exec sleep 30".into()],
            dir.path(),
            "sink",
            "relationships",
            "test",
        )
        .expect("fixture child");
        p.write(b"partial IPC").expect("partial write");
        p.cancel();
        assert!(p.input.is_none(), "abort closes input without writing EOS");
        assert!(p.child.id().is_none(), "abort reaps immediate child");
    }
}
