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

/// Parse a tool call's argument text. No text means no arguments, which
/// providers and tools expect as an empty object.
fn parse_arguments(text: &str) -> serde_json::Value {
    if text.is_empty() {
        return serde_json::json!({});
    }
    serde_json::from_str(text).unwrap_or_default()
}

/// Assemble tool calls from a sequence of ToolCallStart/ToolCallDelta chunks.
pub fn collect_tool_calls(chunks: &[Chunk]) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut current_name: Option<String> = None;
    let mut current_id: Option<String> = None;
    let mut current_args = String::new();

    for chunk in chunks {
        match chunk {
            Chunk::ToolCallStart { name, id } => {
                // Flush previous tool call if any
                if let Some(prev_name) = current_name.take() {
                    let arguments = parse_arguments(&current_args);
                    calls.push(ToolCall {
                        name: prev_name,
                        arguments,
                        tool_call_id: current_id.take(),
                    });
                    current_args.clear();
                }
                current_name = Some(name.clone());
                current_id = id.clone();
            }
            Chunk::ToolCallDelta { content } => {
                current_args.push_str(content);
            }
            _ => {}
        }
    }
    // Flush last tool call
    if let Some(name) = current_name {
        let arguments = parse_arguments(&current_args);
        calls.push(ToolCall {
            name,
            arguments,
            tool_call_id: current_id,
        });
    }
    calls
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
