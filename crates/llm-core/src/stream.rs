use std::pin::Pin;

use futures::Stream;

use crate::error::LlmError;
use crate::types::{ToolCall, Usage};

#[derive(Debug, Clone, PartialEq)]
pub enum Chunk {
    Text(String),
    ToolCallStart { name: String, id: Option<String> },
    ToolCallDelta { content: String },
    Usage(Usage),
    /// Why the model stopped generating. Sent at most once per response.
    Stop(StopReason),
    Done,
}

/// Provider-neutral reason a response ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    EndTurn,
    ToolUse,
    /// The output token limit or the context window cut the reply off.
    MaxTokens,
    /// The model declined to answer.
    Refusal,
    /// A reason this crate does not know, verbatim from the provider.
    Other(String),
}

impl StopReason {
    /// Stable name used in JSON output, the subprocess protocol and the
    /// bindings.
    pub fn as_str(&self) -> &str {
        match self {
            StopReason::EndTurn => "end_turn",
            StopReason::ToolUse => "tool_use",
            StopReason::MaxTokens => "max_tokens",
            StopReason::Refusal => "refusal",
            StopReason::Other(reason) => reason,
        }
    }
}

/// Inverse of [`StopReason::as_str`]; unknown names become `Other`.
impl From<&str> for StopReason {
    fn from(name: &str) -> Self {
        match name {
            "end_turn" => StopReason::EndTurn,
            "tool_use" => StopReason::ToolUse,
            "max_tokens" => StopReason::MaxTokens,
            "refusal" => StopReason::Refusal,
            other => StopReason::Other(other.to_string()),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub type ResponseStream = Pin<Box<dyn Stream<Item = Result<Chunk, LlmError>> + Send>>;

#[cfg(target_arch = "wasm32")]
pub type ResponseStream = Pin<Box<dyn Stream<Item = Result<Chunk, LlmError>>>>;

/// Extract concatenated text from a slice of chunks.
pub fn collect_text(chunks: &[Chunk]) -> String {
    let mut text = String::new();
    for chunk in chunks {
        if let Chunk::Text(t) = chunk {
            text.push_str(t);
        }
    }
    text
}

/// A tool call whose argument text has not been parsed yet.
struct RawToolCall {
    name: String,
    id: Option<String>,
    arguments: String,
}

impl RawToolCall {
    /// Parse the argument text. No text means no arguments, which providers
    /// and tools expect as an empty object.
    fn parse_arguments(&self) -> serde_json::Result<serde_json::Value> {
        if self.arguments.is_empty() {
            return Ok(serde_json::json!({}));
        }
        serde_json::from_str(&self.arguments)
    }

    fn with_arguments(self, arguments: serde_json::Value) -> ToolCall {
        ToolCall {
            name: self.name,
            arguments,
            tool_call_id: self.id,
        }
    }
}

/// Assemble the tool calls in `chunks`, without parsing their arguments.
/// Arguments before the first call belong to none and are left out.
fn collect_raw_tool_calls(chunks: &[Chunk]) -> Vec<RawToolCall> {
    let mut calls: Vec<RawToolCall> = Vec::new();
    for chunk in chunks {
        match chunk {
            Chunk::ToolCallStart { name, id } => calls.push(RawToolCall {
                name: name.clone(),
                id: id.clone(),
                arguments: String::new(),
            }),
            Chunk::ToolCallDelta { content } => {
                if let Some(call) = calls.last_mut() {
                    call.arguments.push_str(content);
                }
            }
            _ => {}
        }
    }
    calls
}

/// Assemble tool calls from a sequence of ToolCallStart/ToolCallDelta chunks.
///
/// Arguments that are not valid JSON become `null`, so use this to report
/// calls, not to run them: `chain()` rejects such a call.
pub fn collect_tool_calls(chunks: &[Chunk]) -> Vec<ToolCall> {
    collect_raw_tool_calls(chunks)
        .into_iter()
        .map(|call| {
            let arguments = call.parse_arguments().unwrap_or_default();
            call.with_arguments(arguments)
        })
        .collect()
}

/// Like [`collect_tool_calls`], but fail if arguments come before any call, or
/// if those of a call are not valid JSON. The check is on the parse result because `null` is valid JSON
/// that a model can send.
pub(crate) fn try_collect_tool_calls(chunks: &[Chunk]) -> crate::Result<Vec<ToolCall>> {
    let stray_arguments = chunks
        .iter()
        .take_while(|c| !matches!(c, Chunk::ToolCallStart { .. }))
        .any(|c| matches!(c, Chunk::ToolCallDelta { content } if !content.is_empty()));
    if stray_arguments {
        return Err(LlmError::Provider(
            "received tool call arguments before the start of a call".into(),
        ));
    }
    collect_raw_tool_calls(chunks)
        .into_iter()
        .map(|call| match call.parse_arguments() {
            Ok(arguments) => Ok(call.with_arguments(arguments)),
            Err(e) => Err(LlmError::Provider(format!(
                "the arguments of tool call \"{}\" are not valid JSON: {e}",
                call.name
            ))),
        })
        .collect()
}

/// Extract the last Usage chunk, if any.
pub fn collect_usage(chunks: &[Chunk]) -> Option<Usage> {
    chunks.iter().rev().find_map(|c| {
        if let Chunk::Usage(u) = c {
            Some(u.clone())
        } else {
            None
        }
    })
}

/// Extract the last stop reason, if any.
pub fn collect_stop_reason(chunks: &[Chunk]) -> Option<StopReason> {
    chunks.iter().rev().find_map(|c| match c {
        Chunk::Stop(reason) => Some(reason.clone()),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    #[test]
    fn chunk_text_carries_content() {
        let chunk = Chunk::Text("hello".into());
        if let Chunk::Text(t) = &chunk {
            assert_eq!(t, "hello");
        } else {
            panic!("expected Text chunk");
        }
    }

    #[test]
    fn chunk_tool_call_start() {
        let chunk = Chunk::ToolCallStart {
            name: "search".into(),
            id: Some("tc_1".into()),
        };
        if let Chunk::ToolCallStart { name, id } = &chunk {
            assert_eq!(name, "search");
            assert_eq!(id.as_deref(), Some("tc_1"));
        } else {
            panic!("expected ToolCallStart");
        }
    }

    #[test]
    fn chunk_tool_call_delta() {
        let chunk = Chunk::ToolCallDelta {
            content: r#"{"query":"#.into(),
        };
        if let Chunk::ToolCallDelta { content } = &chunk {
            assert_eq!(content, r#"{"query":"#);
        } else {
            panic!("expected ToolCallDelta");
        }
    }

    #[test]
    fn chunk_usage() {
        let usage = Usage {
            input: Some(10),
            output: Some(5),
            details: None,
        };
        let chunk = Chunk::Usage(usage.clone());
        if let Chunk::Usage(u) = &chunk {
            assert_eq!(u, &usage);
        } else {
            panic!("expected Usage chunk");
        }
    }

    #[test]
    fn chunk_done() {
        let chunk = Chunk::Done;
        assert!(matches!(chunk, Chunk::Done));
    }

    #[tokio::test]
    async fn response_stream_collects_text() {
        let chunks = vec![
            Ok(Chunk::Text("Hello".into())),
            Ok(Chunk::Text(" world".into())),
            Ok(Chunk::Done),
        ];
        let stream: ResponseStream = Box::pin(futures::stream::iter(chunks));
        let collected: Vec<_> = stream.collect().await;
        assert_eq!(collected.len(), 3);

        let mut text = String::new();
        for item in &collected {
            if let Ok(Chunk::Text(t)) = item {
                text.push_str(t);
            }
        }
        assert_eq!(text, "Hello world");
    }

    #[tokio::test]
    async fn response_stream_propagates_error() {
        let chunks: Vec<Result<Chunk, LlmError>> = vec![
            Ok(Chunk::Text("Hi".into())),
            Err(LlmError::Provider("connection reset".into())),
        ];
        let stream: ResponseStream = Box::pin(futures::stream::iter(chunks));
        let collected: Vec<_> = stream.collect().await;
        assert_eq!(collected.len(), 2);
        assert!(collected[0].is_ok());
        assert!(collected[1].is_err());
    }

    #[test]
    fn collect_text_from_chunks() {
        let chunks = vec![
            Chunk::Text("Hello".into()),
            Chunk::Text(" ".into()),
            Chunk::ToolCallStart {
                name: "x".into(),
                id: None,
            },
            Chunk::Text("world".into()),
            Chunk::Done,
        ];
        let text = collect_text(&chunks);
        assert_eq!(text, "Hello world");
    }

    #[test]
    fn collect_tool_calls_from_chunks() {
        let chunks = vec![
            Chunk::Text("Let me search.".into()),
            Chunk::ToolCallStart {
                name: "search".into(),
                id: Some("tc_1".into()),
            },
            Chunk::ToolCallDelta {
                content: r#"{"query":"#.into(),
            },
            Chunk::ToolCallDelta {
                content: r#""rust"}"#.into(),
            },
            Chunk::Done,
        ];
        let calls = collect_tool_calls(&chunks);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(calls[0].tool_call_id.as_deref(), Some("tc_1"));
        assert_eq!(calls[0].arguments, serde_json::json!({"query": "rust"}));
    }

    #[test]
    fn collect_tool_calls_without_arguments_yields_empty_objects() {
        // Claude streams no argument text for a tool that takes none.
        let start = |id: &str| Chunk::ToolCallStart { name: "now".into(), id: Some(id.into()) };
        let calls = collect_tool_calls(&[start("tc_1"), start("tc_2"), Chunk::Done]);
        let arguments: Vec<_> = calls.iter().map(|c| c.arguments.clone()).collect();
        assert_eq!(arguments, [serde_json::json!({}), serde_json::json!({})]);
    }

    #[test]
    fn collect_tool_calls_ignores_arguments_before_any_call() {
        let chunks = vec![
            Chunk::ToolCallDelta { content: "{\"label\":\"stray\"}".into() },
            Chunk::ToolCallStart { name: "record".into(), id: None },
        ];
        let calls = collect_tool_calls(&chunks);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, serde_json::json!({}));
    }

    #[test]
    fn collect_tool_calls_multiple() {
        let chunks = vec![
            Chunk::ToolCallStart {
                name: "a".into(),
                id: Some("1".into()),
            },
            Chunk::ToolCallDelta {
                content: r#"{}"#.into(),
            },
            Chunk::ToolCallStart {
                name: "b".into(),
                id: Some("2".into()),
            },
            Chunk::ToolCallDelta {
                content: r#"{}"#.into(),
            },
            Chunk::Done,
        ];
        let calls = collect_tool_calls(&chunks);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].name, "b");
    }

    #[test]
    fn collect_usage_from_chunks() {
        let chunks = vec![
            Chunk::Text("Hi".into()),
            Chunk::Usage(Usage {
                input: Some(5),
                output: Some(1),
                details: None,
            }),
            Chunk::Done,
        ];
        let usage = collect_usage(&chunks);
        assert!(usage.is_some());
        assert_eq!(usage.unwrap().input, Some(5));
    }

    #[test]
    fn collect_usage_returns_none_when_absent() {
        let chunks = vec![Chunk::Text("Hi".into()), Chunk::Done];
        assert!(collect_usage(&chunks).is_none());
    }

    #[test]
    fn collect_stop_reason_returns_last() {
        let chunks = vec![
            Chunk::Stop(StopReason::ToolUse),
            Chunk::Text("hi".into()),
            Chunk::Stop(StopReason::MaxTokens),
            Chunk::Done,
        ];
        assert_eq!(collect_stop_reason(&chunks), Some(StopReason::MaxTokens));
        assert_eq!(collect_stop_reason(&[Chunk::Done]), None);
    }

    #[test]
    fn stop_reason_as_str_is_snake_case() {
        assert_eq!(StopReason::EndTurn.as_str(), "end_turn");
        assert_eq!(StopReason::ToolUse.as_str(), "tool_use");
        assert_eq!(StopReason::MaxTokens.as_str(), "max_tokens");
        assert_eq!(StopReason::Refusal.as_str(), "refusal");
        assert_eq!(StopReason::Other("pause_turn".into()).as_str(), "pause_turn");
    }
}
