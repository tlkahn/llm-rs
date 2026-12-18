use std::path::PathBuf;
use std::process::ExitStatus;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use llm_core::{Chunk, LlmError, ModelInfo, Prompt, Provider, ResponseStream};
use tokio::io::{AsyncBufReadExt, AsyncReadExt};
use tokio::process::ChildStderr;
use tokio::task::JoinHandle;

use super::discovery::{self, KeyRequirement};
use super::protocol::{ProtocolChunk, ProviderRequest, ProviderResponse};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// How long to wait for the rest of stderr after a process has failed.
const STDERR_GRACE: Duration = Duration::from_millis(500);

/// How much of the end of stderr to keep for the error message.
const STDERR_LIMIT: usize = 8 * 1024;

/// A provider backed by an external subprocess (`llm-provider-*`).
pub struct SubprocessProvider {
    binary: PathBuf,
    provider_id: String,
    model_list: Vec<ModelInfo>,
    key_requirement: KeyRequirement,
}

impl SubprocessProvider {
    /// Create a SubprocessProvider by fetching metadata from the binary.
    pub async fn from_binary(path: PathBuf) -> llm_core::Result<Self> {
        Self::from_binary_with_timeout(path, DEFAULT_TIMEOUT).await
    }

    /// Create with custom timeout for metadata fetching.
    pub async fn from_binary_with_timeout(
        path: PathBuf,
        timeout: Duration,
    ) -> llm_core::Result<Self> {
        let provider_id = discovery::fetch_provider_id(&path, timeout).await?;
        let model_list = discovery::fetch_provider_models(&path, timeout).await?;
        let key_requirement = discovery::fetch_provider_key_info(&path, timeout).await?;

        Ok(Self {
            binary: path,
            provider_id,
            model_list,
            key_requirement,
        })
    }

    /// Create from pre-fetched metadata (for testing).
    #[cfg(test)]
    pub fn new(
        binary: PathBuf,
        provider_id: String,
        model_list: Vec<ModelInfo>,
        key_requirement: KeyRequirement,
    ) -> Self {
        Self {
            binary,
            provider_id,
            model_list,
            key_requirement,
        }
    }
}

/// Reads a process's stderr in the background, so that the process never blocks
/// on a full pipe. Keeps the last `STDERR_LIMIT` bytes. Dropping it stops the
/// reader and closes the pipe.
struct StderrDrain {
    output: Arc<Mutex<Vec<u8>>>,
    task: JoinHandle<()>,
}

impl StderrDrain {
    fn start(mut stderr: ChildStderr) -> Self {
        let output = Arc::new(Mutex::new(Vec::new()));
        let shared = Arc::clone(&output);
        let task = tokio::spawn(async move {
            let mut buf = [0; 4096];
            while let Ok(n @ 1..) = stderr.read(&mut buf).await {
                let mut output = shared.lock().unwrap();
                output.extend_from_slice(&buf[..n]);
                let excess = output.len().saturating_sub(STDERR_LIMIT);
                output.drain(..excess);
            }
        });
        Self { output, task }
    }

    /// Return the output once stderr closes. A background process that
    /// inherited stderr can keep it open, so the wait is limited.
    async fn finish(mut self) -> Vec<u8> {
        let _ = tokio::time::timeout(STDERR_GRACE, &mut self.task).await;
        std::mem::take(&mut *self.output.lock().unwrap())
    }
}

/// A background process that inherited stderr can keep the pipe open for good,
/// so without this every reply in `llm chat` could leave a reader behind.
impl Drop for StderrDrain {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Return an error with the process's stderr if it exited with a failure.
fn check_exit(status: ExitStatus, stderr: &[u8]) -> llm_core::Result<()> {
    if status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(stderr);
    let message = match stderr.trim() {
        "" => "no error message",
        text => text,
    };
    Err(LlmError::Provider(format!(
        "subprocess provider exited with {status}: {message}"
    )))
}

#[async_trait]
impl Provider for SubprocessProvider {
    fn id(&self) -> &str {
        &self.provider_id
    }

    fn models(&self) -> Vec<ModelInfo> {
        self.model_list.clone()
    }

    fn needs_key(&self) -> Option<&str> {
        if self.key_requirement.needed {
            Some(self.provider_id.as_str())
        } else {
            None
        }
    }

    fn key_env_var(&self) -> Option<&str> {
        self.key_requirement.env_var.as_deref()
    }

    async fn execute(
        &self,
        model: &str,
        prompt: &Prompt,
        key: Option<&str>,
        stream: bool,
    ) -> llm_core::Result<ResponseStream> {
        let request = ProviderRequest {
            model: model.to_string(),
            prompt: prompt.clone(),
            key: key.map(String::from),
            stream,
        };

        let request_json = serde_json::to_string(&request)
            .map_err(|e| LlmError::Provider(format!("failed to serialize request: {e}")))?;

        let mut child = tokio::process::Command::new(&self.binary)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| {
                LlmError::Provider(format!(
                    "failed to spawn {}: {e}",
                    self.binary.display()
                ))
            })?;

        // Read stderr from the start. Once the pipe is full, the process blocks.
        let stderr = if stream { child.stderr.take() } else { None };
        let stderr = stderr.map(StderrDrain::start);

        // Write request to stdin
        if let Some(mut stdin) = child.stdin.take() {
            use tokio::io::AsyncWriteExt;
            stdin
                .write_all(request_json.as_bytes())
                .await
                .map_err(|e| LlmError::Provider(format!("failed to write to stdin: {e}")))?;
            drop(stdin);
        }

        if stream {
            // Streaming: read stdout line by line, parse each as ProtocolChunk
            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| LlmError::Provider("no stdout from subprocess".into()))?;

            let reader = tokio::io::BufReader::new(stdout);
            let mut lines = reader.lines();

            let stream = async_stream::try_stream! {
                while let Some(line) = lines.next_line().await
                    .map_err(|e| LlmError::Provider(format!("failed to read stdout: {e}")))?
                {
                    let line = line.trim().to_string();
                    if line.is_empty() {
                        continue;
                    }
                    let pc: ProtocolChunk = serde_json::from_str(&line)
                        .map_err(|e| LlmError::Provider(
                            format!("malformed JSONL from subprocess: {e}: {line}")
                        ))?;
                    yield Chunk::from(pc);
                }

                // A failed process may have stopped partway through the reply.
                let status = child.wait().await
                    .map_err(|e| LlmError::Provider(format!("subprocess wait error: {e}")))?;
                let stderr = match stderr {
                    Some(drain) if !status.success() => drain.finish().await,
                    _ => Vec::new(),
                };
                check_exit(status, &stderr)?;
            };

            Ok(Box::pin(stream))
        } else {
            // Non-streaming: read all stdout, parse as ProviderResponse
            let output = child.wait_with_output().await.map_err(|e| {
                LlmError::Provider(format!("subprocess execution error: {e}"))
            })?;

            check_exit(output.status, &output.stderr)?;

            let resp: ProviderResponse =
                serde_json::from_slice(&output.stdout).map_err(|e| {
                    LlmError::Provider(format!("invalid response from subprocess: {e}"))
                })?;

            // Convert to chunks
            let mut chunks: Vec<Result<Chunk, LlmError>> = Vec::new();
            if !resp.text.is_empty() {
                chunks.push(Ok(Chunk::Text(resp.text)));
            }
            for tc in &resp.tool_calls {
                chunks.push(Ok(Chunk::ToolCallStart {
                    name: tc.name.clone(),
                    id: tc.tool_call_id.clone(),
                }));
                chunks.push(Ok(Chunk::ToolCallDelta {
                    content: tc.arguments.to_string(),
                }));
            }
            if let Some(usage) = resp.usage {
                chunks.push(Ok(Chunk::Usage(llm_core::Usage {
                    input: Some(usage.input),
                    output: Some(usage.output),
                    details: None,
                })));
            }
            if let Some(reason) = &resp.stop_reason {
                chunks.push(Ok(Chunk::Stop(reason.as_str().into())));
            }
            chunks.push(Ok(Chunk::Done));

            Ok(Box::pin(futures::stream::iter(chunks)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::write_script;
    use super::*;
    use futures::StreamExt;
    use llm_core::{collect_text, collect_tool_calls, collect_usage};

    fn make_echo_provider(dir: &std::path::Path) -> SubprocessProvider {
        let script = write_script(
            dir,
            "llm-provider-echo",
            r#"#!/bin/sh
# Read the request from stdin
read request

# Extract stream flag and text
stream=$(echo "$request" | python3 -c "import sys,json; print(json.load(sys.stdin)['stream'])")
text=$(echo "$request" | python3 -c "import sys,json; print(json.load(sys.stdin)['prompt']['text'])")

if [ "$stream" = "True" ]; then
    echo "{\"type\":\"text\",\"content\":\"echo: $text\"}"
    echo "{\"type\":\"usage\",\"input\":5,\"output\":10}"
    echo "{\"type\":\"done\"}"
else
    echo "{\"text\":\"echo: $text\",\"tool_calls\":[],\"usage\":{\"input\":5,\"output\":10}}"
fi
"#,
        );

        SubprocessProvider::new(
            script,
            "echo".into(),
            vec![ModelInfo {
                id: "echo-model".into(),
                can_stream: true,
                supports_tools: false,
                supports_schema: false,
                attachment_types: Vec::new(),
            }],
            KeyRequirement {
                needed: false,
                env_var: None,
            },
        )
    }

    #[test]
    fn provider_id_returns_id() {
        let dir = tempfile::TempDir::new().unwrap();
        let provider = make_echo_provider(dir.path());
        assert_eq!(provider.id(), "echo");
    }

    #[test]
    fn provider_models_returns_list() {
        let dir = tempfile::TempDir::new().unwrap();
        let provider = make_echo_provider(dir.path());
        let models = provider.models();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "echo-model");
    }

    #[test]
    fn provider_needs_key_reflects_requirement() {
        let dir = tempfile::TempDir::new().unwrap();
        let no_key = make_echo_provider(dir.path());
        assert_eq!(no_key.needs_key(), None);
        assert_eq!(no_key.key_env_var(), None);

        let with_key = SubprocessProvider::new(
            dir.path().join("dummy"),
            "test".into(),
            vec![],
            KeyRequirement {
                needed: true,
                env_var: Some("MY_KEY".into()),
            },
        );
        assert_eq!(with_key.needs_key(), Some("test"));
        assert_eq!(with_key.key_env_var(), Some("MY_KEY"));
    }

    #[tokio::test]
    async fn non_streaming_execution() {
        let dir = tempfile::TempDir::new().unwrap();
        let provider = make_echo_provider(dir.path());
        let prompt = Prompt::new("hello");

        let stream = provider
            .execute("echo-model", &prompt, None, false)
            .await
            .unwrap();
        let chunks: Vec<Chunk> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();

        let text = collect_text(&chunks);
        assert_eq!(text, "echo: hello");
        let usage = collect_usage(&chunks).unwrap();
        assert_eq!(usage.input, Some(5));
        assert_eq!(usage.output, Some(10));
    }

    #[tokio::test]
    async fn streaming_execution() {
        let dir = tempfile::TempDir::new().unwrap();
        let provider = make_echo_provider(dir.path());
        let prompt = Prompt::new("world");

        let stream = provider
            .execute("echo-model", &prompt, None, true)
            .await
            .unwrap();
        let chunks: Vec<Chunk> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();

        let text = collect_text(&chunks);
        assert_eq!(text, "echo: world");
        let usage = collect_usage(&chunks).unwrap();
        assert_eq!(usage.input, Some(5));
    }

    #[tokio::test]
    async fn non_streaming_error_on_nonzero_exit() {
        let dir = tempfile::TempDir::new().unwrap();
        let script = write_script(
            dir.path(),
            "llm-provider-fail",
            "#!/bin/sh\necho 'provider error' >&2\nexit 1",
        );
        let provider = SubprocessProvider::new(
            script,
            "fail".into(),
            vec![ModelInfo::new("fail-model")],
            KeyRequirement {
                needed: false,
                env_var: None,
            },
        );

        let result = provider
            .execute("fail-model", &Prompt::new("test"), None, false)
            .await;
        let err = match result {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected error"),
        };
        assert!(err.contains("provider error"), "got: {err}");
    }

    #[tokio::test]
    async fn streaming_error_on_nonzero_exit() {
        let dir = tempfile::TempDir::new().unwrap();
        let script = write_script(
            dir.path(),
            "llm-provider-crash",
            r#"#!/bin/sh
read _
echo '{"type":"tool_call_start","name":"search","id":"tc_1"}'
echo 'quota used up' >&2
exit 1
"#,
        );
        let provider = SubprocessProvider::new(
            script,
            "crash".into(),
            vec![ModelInfo::new("crash-model")],
            KeyRequirement {
                needed: false,
                env_var: None,
            },
        );

        let items: Vec<_> = provider
            .execute("crash-model", &Prompt::new("test"), None, true)
            .await
            .unwrap()
            .collect()
            .await;

        assert_eq!(items.len(), 2, "{items:?}");
        assert!(matches!(&items[0], Ok(Chunk::ToolCallStart { .. })), "{items:?}");
        let err = items[1].as_ref().unwrap_err().to_string();
        assert!(err.contains("exited with"), "got: {err}");
        assert!(err.contains("quota used up"), "got: {err}");
    }

    /// Stream one reply from a provider that reads its request, then runs
    /// `script`. Panics if that takes longer than 5 seconds.
    async fn stream_from_script(script: &str) -> Vec<llm_core::Result<Chunk>> {
        let dir = tempfile::TempDir::new().unwrap();
        let binary = write_script(
            dir.path(),
            "llm-provider-script",
            &format!("#!/bin/sh\nread _\n{script}"),
        );
        let provider = SubprocessProvider::new(
            binary,
            "script".into(),
            vec![ModelInfo::new("script-model")],
            KeyRequirement {
                needed: false,
                env_var: None,
            },
        );
        let prompt = Prompt::new("test");
        let reply = async {
            let stream = provider.execute("script-model", &prompt, None, true).await;
            stream.unwrap().collect().await
        };
        tokio::time::timeout(Duration::from_secs(5), reply)
            .await
            .expect("the provider did not finish in time")
    }

    #[tokio::test]
    async fn streaming_survives_large_stderr() {
        // Far more than a pipe holds, so the process blocks until it is read.
        let items = stream_from_script(
            r#"echo '{"type":"text","content":"hi"}'
head -c 2097152 /dev/zero | tr '\0' x >&2
exit 1
"#,
        )
        .await;
        assert_eq!(items.len(), 2, "got {} items", items.len());
        assert_eq!(items[0].as_ref().unwrap(), &Chunk::Text("hi".into()));
        let err = items[1].as_ref().unwrap_err().to_string();
        assert!(err.contains("exited with"), "got {} bytes", err.len());
    }

    #[tokio::test]
    async fn streaming_success_ignores_inherited_stderr() {
        // The background process keeps stderr open after the provider exits.
        let items = stream_from_script(
            r#"echo '{"type":"text","content":"hi"}'
sleep 10 >/dev/null &
exit 0
"#,
        )
        .await;
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(items[0].as_ref().unwrap(), &Chunk::Text("hi".into()));
    }

    #[tokio::test]
    async fn streaming_failure_reports_stderr_despite_inherited_handle() {
        let items = stream_from_script("echo oops >&2\nsleep 10 >/dev/null &\nexit 1\n").await;
        assert_eq!(items.len(), 1, "{items:?}");
        let err = items[0].as_ref().unwrap_err().to_string();
        assert!(err.contains("oops"), "got: {err}");
    }

    #[tokio::test]
    async fn streaming_error_keeps_only_the_end_of_stderr() {
        let items = stream_from_script(
            "head -c 100000 /dev/zero | tr '\\0' x >&2\necho 'the real cause' >&2\nexit 1\n",
        )
        .await;
        let err = items[0].as_ref().unwrap_err().to_string();
        assert!(err.ends_with("the real cause"), "got {} bytes", err.len());
        assert!(err.len() < STDERR_LIMIT + 200, "got {} bytes", err.len());
    }

    /// A running process that holds its stderr open, and the drain that reads
    /// it. The process ends when it is dropped.
    fn drain_of_running_process() -> (tokio::process::Child, StderrDrain) {
        let mut child = tokio::process::Command::new("sleep")
            .arg("10")
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let drain = StderrDrain::start(child.stderr.take().unwrap());
        (child, drain)
    }

    /// Wait up to 1 second for the reader to let go of the shared buffer.
    async fn reader_stops(buffer: std::sync::Weak<Mutex<Vec<u8>>>) -> bool {
        let stopped = async {
            while buffer.strong_count() > 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(1), stopped).await.is_ok()
    }

    #[tokio::test]
    async fn dropping_the_drain_stops_the_reader() {
        let (_child, drain) = drain_of_running_process();
        let buffer = Arc::downgrade(&drain.output);
        drop(drain);
        assert!(reader_stops(buffer).await, "the reader is still running");
    }

    #[tokio::test]
    async fn finish_stops_the_reader_after_the_grace_period() {
        let (_child, drain) = drain_of_running_process();
        let buffer = Arc::downgrade(&drain.output);
        drain.finish().await;
        assert!(reader_stops(buffer).await, "the reader is still running");
    }

    #[tokio::test]
    async fn streaming_malformed_jsonl() {
        let dir = tempfile::TempDir::new().unwrap();
        let script = write_script(
            dir.path(),
            "llm-provider-bad",
            "#!/bin/sh\nread _\necho 'not json'",
        );
        let provider = SubprocessProvider::new(
            script,
            "bad".into(),
            vec![ModelInfo::new("bad-model")],
            KeyRequirement {
                needed: false,
                env_var: None,
            },
        );

        let stream = provider
            .execute("bad-model", &Prompt::new("test"), None, true)
            .await
            .unwrap();
        let results: Vec<_> = stream.collect().await;
        // Should have at least one error
        assert!(results.iter().any(|r| r.is_err()));
    }

    #[tokio::test]
    async fn non_streaming_with_tool_calls() {
        let dir = tempfile::TempDir::new().unwrap();
        let script = write_script(
            dir.path(),
            "llm-provider-tools",
            r#"#!/bin/sh
read _
echo '{"text":"Let me search","tool_calls":[{"name":"search","arguments":{"query":"rust"},"tool_call_id":"tc_1"}],"usage":{"input":10,"output":20}}'
"#,
        );
        let provider = SubprocessProvider::new(
            script,
            "tools".into(),
            vec![ModelInfo {
                id: "tools-model".into(),
                can_stream: true,
                supports_tools: true,
                supports_schema: false,
                attachment_types: Vec::new(),
            }],
            KeyRequirement {
                needed: false,
                env_var: None,
            },
        );

        let stream = provider
            .execute("tools-model", &Prompt::new("search rust"), None, false)
            .await
            .unwrap();
        let chunks: Vec<Chunk> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();

        let text = collect_text(&chunks);
        assert_eq!(text, "Let me search");
        let tool_calls = collect_tool_calls(&chunks);
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].name, "search");
        assert_eq!(tool_calls[0].tool_call_id.as_deref(), Some("tc_1"));
    }

    #[tokio::test]
    async fn streamed_stop_line_becomes_chunk() {
        let dir = tempfile::TempDir::new().unwrap();
        let script = write_script(
            dir.path(),
            "llm-provider-stream-stop",
            r#"#!/bin/sh
read _
echo '{"type":"text","content":"cut"}'
echo '{"type":"stop","reason":"max_tokens"}'
echo '{"type":"done"}'
"#,
        );
        let provider = SubprocessProvider::new(
            script,
            "stream-stop".into(),
            vec![ModelInfo::new("stop-model")],
            KeyRequirement {
                needed: false,
                env_var: None,
            },
        );

        let chunks: Vec<Chunk> = provider
            .execute("stop-model", &Prompt::new("test"), None, true)
            .await
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
            .await;

        assert_eq!(
            chunks,
            vec![
                Chunk::Text("cut".into()),
                Chunk::Stop(llm_core::StopReason::MaxTokens),
                Chunk::Done,
            ]
        );
    }

    #[tokio::test]
    async fn provider_response_stop_reason_becomes_chunk() {
        let dir = tempfile::TempDir::new().unwrap();
        let script = write_script(
            dir.path(),
            "llm-provider-stop",
            "#!/bin/sh\nread _\necho '{\"text\":\"cut\",\"usage\":null,\"stop_reason\":\"max_tokens\"}'",
        );
        let provider = SubprocessProvider::new(
            script,
            "stop".into(),
            vec![ModelInfo::new("stop-model")],
            KeyRequirement {
                needed: false,
                env_var: None,
            },
        );

        let chunks: Vec<Chunk> = provider
            .execute("stop-model", &Prompt::new("test"), None, false)
            .await
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
            .await;

        assert_eq!(
            llm_core::collect_stop_reason(&chunks),
            Some(llm_core::StopReason::MaxTokens)
        );
    }
}
