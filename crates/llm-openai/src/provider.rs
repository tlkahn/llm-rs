use async_trait::async_trait;
use futures::{SinkExt, StreamExt};
use llm_core::stream::{Chunk, ResponseStream};
use llm_core::types::{ModelInfo, Prompt, Usage};
use llm_core::{LlmError, Provider, Result, StopReason};
use reqwest::Client;

use crate::messages::build_messages;
use crate::sse::SseParser;
use crate::types::{
    ChatRequest, ChatResponse, ChatTool, ChatToolFunction, DeltaToolCall, ErrorResponse,
    JsonSchemaFormat, ResponseFormat, StreamOptions,
};

/// Listed models that cannot use tools over Chat Completions.
const TOOLLESS_MODELS: &[&str] = &["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"];

/// Which field carries the `max_tokens` option. GPT-6 models reject the older
/// `max_tokens`, while many compatible servers know only that one, so every
/// other model keeps it.
fn uses_max_completion_tokens(model: &str) -> bool {
    model.starts_with("gpt-6")
}

/// `None` for a blank reason: some servers send "" instead of `null` while the
/// reply is still running.
fn map_finish_reason(reason: &str) -> Option<StopReason> {
    if reason.trim().is_empty() {
        return None;
    }
    Some(match reason {
        "stop" => StopReason::EndTurn,
        "tool_calls" => StopReason::ToolUse,
        "length" => StopReason::MaxTokens,
        "content_filter" => StopReason::Refusal,
        other => StopReason::Other(other.to_string()),
    })
}

/// Tool calls of a streamed reply, in the order they started.
///
/// The API may interleave the arguments of several calls and tells them apart
/// by index. `Chunk::ToolCallDelta` has no index and belongs to the latest
/// start, so calls are passed on whole, once the reply is complete.
#[derive(Default)]
struct PendingCalls(Vec<PendingCall>);

struct PendingCall {
    index: u32,
    id: Option<String>,
    /// Missing until a delta brings it: some servers send the ID first.
    name: Option<String>,
    arguments: String,
}

/// Some servers send an empty ID or name instead of leaving it out.
fn non_blank(value: Option<&str>) -> Option<&str> {
    value.filter(|value| !value.trim().is_empty())
}

impl PendingCalls {
    fn add(&mut self, delta: &DeltaToolCall) {
        let function = delta.function.as_ref();
        let name = non_blank(function.and_then(|f| f.name.as_deref()));
        let call = self.find_or_start(delta.index, delta.id.as_deref(), name);
        if let Some(id) = non_blank(delta.id.as_deref()) {
            call.id = Some(id.to_string());
        }
        if let Some(name) = name {
            call.name = Some(name.to_string());
        }
        if let Some(arguments) = function.and_then(|f| f.arguments.as_deref()) {
            call.arguments.push_str(arguments);
        }
    }

    /// Find the call that a delta belongs to, or start a new one.
    ///
    /// The index is not enough, because some servers send index 0 for every
    /// call. A delta belongs to the call with its index and ID, if their names
    /// do not differ: some servers repeat both with every fragment. Otherwise
    /// it belongs to the latest call with its index, unless both have an ID or
    /// both have a name.
    fn find_or_start(
        &mut self,
        index: u32,
        id: Option<&str>,
        name: Option<&str>,
    ) -> &mut PendingCall {
        let known_id = non_blank(id);
        let same_id = self.0.iter().rposition(|call| {
            call.index == index
                && known_id.is_some()
                && call.id.as_deref() == known_id
                && (name.is_none() || call.name.is_none() || call.name.as_deref() == name)
        });
        let latest = || {
            let position = self.0.iter().rposition(|call| call.index == index)?;
            let call = &self.0[position];
            let both_have_id = known_id.is_some() && non_blank(call.id.as_deref()).is_some();
            let both_have_name = name.is_some() && call.name.is_some();
            (!both_have_id && !both_have_name).then_some(position)
        };
        let position = same_id.or_else(latest).unwrap_or_else(|| {
            self.0.push(PendingCall {
                index,
                id: id.map(String::from),
                name: None,
                arguments: String::new(),
            });
            self.0.len() - 1
        });
        &mut self.0[position]
    }

    /// The chunks of all calls. Arguments of a call that never got a name are
    /// an error: dropping them could run another tool with none.
    fn into_chunks(self) -> Result<Vec<Chunk>> {
        let mut chunks = Vec::new();
        for call in self.0 {
            if let Some(name) = call.name {
                chunks.push(Chunk::ToolCallStart { name, id: call.id });
            } else if !call.arguments.is_empty() {
                return Err(LlmError::Provider(format!(
                    "received arguments for an unknown tool call (index {})",
                    call.index
                )));
            }
            if !call.arguments.is_empty() {
                chunks.push(Chunk::ToolCallDelta { content: call.arguments });
            }
        }
        Ok(chunks)
    }
}

pub struct OpenAiProvider {
    base_url: String,
    client: Client,
    extra_headers: Vec<(String, String)>,
}

impl OpenAiProvider {
    pub fn new(base_url: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            client: Client::new(),
            extra_headers: Vec::new(),
        }
    }

    pub fn with_extra_headers(base_url: &str, extra_headers: Vec<(String, String)>) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            client: Client::new(),
            extra_headers,
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl Provider for OpenAiProvider {
    fn id(&self) -> &str {
        "openai"
    }

    fn default_attachment_types(&self) -> &'static [&'static str] {
        llm_core::types::DEFAULT_IMAGE_MIME_TYPES
    }

    fn models(&self) -> Vec<ModelInfo> {
        let image_types: Vec<String> = llm_core::types::DEFAULT_IMAGE_MIME_TYPES
            .iter()
            .map(|s| (*s).into())
            .collect();
        [
            "gpt-6-luna",
            "gpt-6.1-terra",
            "gpt-6.2-sol",
            "gpt-6.3-astra",
            "gpt-4o",
            "gpt-4o-mini",
        ]
        .into_iter()
        .map(|id| ModelInfo {
            id: id.into(),
            can_stream: true,
            supports_tools: !TOOLLESS_MODELS.contains(&id),
            supports_schema: true,
            attachment_types: image_types.clone(),
        })
        .collect()
    }

    fn needs_key(&self) -> Option<&str> {
        Some("openai")
    }

    fn key_env_var(&self) -> Option<&str> {
        Some("OPENAI_API_KEY")
    }

    fn validate(&self, model: &str, prompt: &Prompt) -> Result<()> {
        llm_core::max_tokens_option(&prompt.options)?;
        if !prompt.tools.is_empty() && TOOLLESS_MODELS.contains(&model) {
            return Err(LlmError::Model(format!(
                "{model} does not support tools over Chat Completions. \
                 Use gpt-6-luna, or see https://github.com/tlkahn/llm-rs/issues/2"
            )));
        }
        Ok(())
    }

    async fn execute(
        &self,
        model: &str,
        prompt: &Prompt,
        key: Option<&str>,
        stream: bool,
    ) -> Result<ResponseStream> {
        self.validate(model, prompt)?;

        let key = key.ok_or_else(|| {
            LlmError::NeedsKey(
                "No key found - set one with 'llm keys set openai' or export OPENAI_API_KEY"
                    .into(),
            )
        })?;

        // Pre-resolve Path attachments off the async runtime.
        // resolve_prompt_paths returns Cow::Borrowed when no Path attachments
        // exist, so this is zero-cost on the common path.
        #[cfg(not(target_arch = "wasm32"))]
        let resolved_prompt;
        #[cfg(not(target_arch = "wasm32"))]
        let prompt = if prompt.attachments.iter().any(|a| {
            matches!(a.source, llm_core::types::AttachmentSource::Path(_))
        }) {
            let prompt_clone = prompt.clone();
            resolved_prompt = tokio::task::spawn_blocking(move || {
                llm_core::resolve_prompt_paths(&prompt_clone)
                    .map(|cow| cow.into_owned())
            })
            .await
            .map_err(|e| LlmError::Provider(format!("spawn_blocking join error: {e}")))?
            ?;
            &resolved_prompt
        } else {
            prompt
        };

        let messages = build_messages(prompt)?;

        // Convert llm_core::Tool -> ChatTool
        let tools = if prompt.tools.is_empty() {
            None
        } else {
            Some(
                prompt
                    .tools
                    .iter()
                    .map(|t| ChatTool {
                        tool_type: "function".into(),
                        function: ChatToolFunction {
                            name: t.name.clone(),
                            description: t.description.clone(),
                            parameters: t.input_schema.clone(),
                        },
                    })
                    .collect(),
            )
        };

        let schema = prompt.schema.as_ref().map(llm_core::close_schema).transpose()?;
        let response_format = schema.map(|schema| ResponseFormat {
            format_type: "json_schema".into(),
            json_schema: JsonSchemaFormat {
                name: "output".into(),
                strict: true,
                schema,
            },
        });

        let max_tokens = llm_core::max_tokens_option(&prompt.options)?;
        let mut request = ChatRequest {
            model: model.to_string(),
            messages,
            stream: Some(stream),
            stream_options: None,
            temperature: prompt.options.get("temperature").and_then(|v| v.as_f64()),
            max_tokens: max_tokens.filter(|_| !uses_max_completion_tokens(model)),
            max_completion_tokens: max_tokens.filter(|_| uses_max_completion_tokens(model)),
            // Luna only accepts tools over Chat Completions with reasoning off.
            reasoning_effort: (model == "gpt-6-luna" && tools.is_some()).then_some("none"),
            tools,
            tool_choice: None,
            response_format,
        };

        if stream {
            request.stream_options = Some(StreamOptions {
                include_usage: true,
            });
        }

        let mut req = self
            .client
            .post(format!("{}/v1/chat/completions", self.base_url))
            .bearer_auth(key)
            .json(&request);
        for (name, value) in &self.extra_headers {
            req = req.header(name, value);
        }
        let response = req
            .send()
            .await
            .map_err(|e| LlmError::Provider(e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let status_code = status.as_u16();
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown error".into());
            let message = if let Ok(err_resp) = serde_json::from_str::<ErrorResponse>(&body) {
                err_resp.error.message
            } else {
                body
            };
            return Err(LlmError::HttpError { status: status_code, message });
        }

        if stream {
            let byte_stream = response.bytes_stream();
            let (mut tx, rx) =
                futures::channel::mpsc::channel::<std::result::Result<Chunk, LlmError>>(32);

            let parse_future = async move {
                let mut parser = SseParser::new();
                let mut stop_reason = None;
                // Cleared by later content, which the stop reason cannot cover.
                let mut finished = false;
                let mut refused = false;
                let mut calls = PendingCalls::default();
                let mut byte_stream = std::pin::pin!(byte_stream);
                while let Some(result) = byte_stream.next().await {
                    match result {
                        Ok(bytes) => {
                            parser.feed(&bytes);
                            while let Some(event) = parser.next_event() {
                                // Map StreamChunk → Chunk(s)
                                for choice in &event.choices {
                                    if choice.delta.has_content() {
                                        finished = false;
                                    }
                                    if let Some(reason) =
                                        choice.finish_reason.as_deref().and_then(map_finish_reason)
                                    {
                                        stop_reason = Some(reason);
                                        finished = true;
                                    }
                                    if let Some(content) = &choice.delta.content
                                        && !content.is_empty()
                                    {
                                        let _ =
                                            tx.send(Ok(Chunk::Text(content.clone()))).await;
                                    }
                                    if let Some(refusal) = &choice.delta.refusal
                                        && !refusal.is_empty()
                                    {
                                        refused = true;
                                        let _ =
                                            tx.send(Ok(Chunk::Text(refusal.clone()))).await;
                                    }
                                    // Handle tool call deltas
                                    if let Some(tool_calls) = &choice.delta.tool_calls {
                                        for delta in tool_calls {
                                            calls.add(delta);
                                        }
                                    }
                                }
                                if let Some(usage) = &event.usage {
                                    let _ = tx
                                        .send(Ok(Chunk::Usage(Usage {
                                            input: Some(usage.prompt_tokens),
                                            output: Some(usage.completion_tokens),
                                            details: None,
                                        })))
                                        .await;
                                }
                            }
                            if parser.is_done() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(LlmError::Provider(e.to_string()))).await;
                            return;
                        }
                    }
                }
                // A finish reason after all content is enough: some servers leave
                // out `[DONE]`.
                if !finished && !parser.is_done() {
                    let error = LlmError::Provider(
                        "the stream ended before the reply was complete".into(),
                    );
                    let _ = tx.send(Err(error)).await;
                    return;
                }
                let calls = match calls.into_chunks() {
                    Ok(chunks) => chunks,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                };
                for chunk in calls {
                    let _ = tx.send(Ok(chunk)).await;
                }
                // A refusal still finishes with "stop", so it takes precedence.
                if refused {
                    stop_reason = Some(StopReason::Refusal);
                }
                if let Some(reason) = stop_reason {
                    let _ = tx.send(Ok(Chunk::Stop(reason))).await;
                }
                let _ = tx.send(Ok(Chunk::Done)).await;
            };

            #[cfg(not(target_arch = "wasm32"))]
            tokio::spawn(parse_future);

            #[cfg(target_arch = "wasm32")]
            wasm_bindgen_futures::spawn_local(parse_future);

            Ok(Box::pin(rx))
        } else {
            // Non-streaming: parse full JSON response
            let body = response
                .text()
                .await
                .map_err(|e| LlmError::Provider(e.to_string()))?;
            let resp: ChatResponse =
                serde_json::from_str(&body).map_err(|e| LlmError::Provider(e.to_string()))?;

            let mut chunks: Vec<std::result::Result<Chunk, LlmError>> = Vec::new();
            let mut stop_reason = resp
                .choices
                .first()
                .and_then(|c| c.finish_reason.as_deref())
                .and_then(map_finish_reason);

            if let Some(choice) = resp.choices.first()
                && let Some(msg) = &choice.message
            {
                if let Some(content) = &msg.content {
                    let text = content.text_content();
                    if !text.is_empty() {
                        chunks.push(Ok(Chunk::Text(text)));
                    }
                }
                if let Some(refusal) = &msg.refusal
                    && !refusal.is_empty()
                {
                    chunks.push(Ok(Chunk::Text(refusal.clone())));
                    stop_reason = Some(StopReason::Refusal);
                }
                // Handle tool calls in non-streaming response
                if let Some(tool_calls) = &msg.tool_calls {
                    for tc in tool_calls {
                        chunks.push(Ok(Chunk::ToolCallStart {
                            name: tc.function.name.clone(),
                            id: Some(tc.id.clone()),
                        }));
                        chunks.push(Ok(Chunk::ToolCallDelta {
                            content: tc.function.arguments.clone(),
                        }));
                    }
                }
            }

            if let Some(reason) = stop_reason {
                chunks.push(Ok(Chunk::Stop(reason)));
            }

            if let Some(usage) = &resp.usage {
                chunks.push(Ok(Chunk::Usage(Usage {
                    input: Some(usage.prompt_tokens),
                    output: Some(usage.completion_tokens),
                    details: None,
                })));
            }

            chunks.push(Ok(Chunk::Done));

            Ok(Box::pin(futures::stream::iter(chunks)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;
    use llm_core::collect_stop_reason;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn make_provider(base_url: &str) -> OpenAiProvider {
        OpenAiProvider::new(base_url)
    }

    // --- Unit tests ---

    #[test]
    fn provider_id_is_openai() {
        let p = make_provider("http://unused");
        assert_eq!(p.id(), "openai");
    }

    #[test]
    fn provider_lists_two_models() {
        let p = make_provider("http://unused");
        let models = p.models();
        assert_eq!(models.len(), 6);
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert!(ids.contains(&"gpt-4o"));
        assert!(ids.contains(&"gpt-4o-mini"));
    }

    #[test]
    fn provider_default_attachment_types_returns_image_mimes() {
        let p = make_provider("http://unused");
        assert_eq!(
            p.default_attachment_types(),
            llm_core::types::DEFAULT_IMAGE_MIME_TYPES
        );
    }

    #[test]
    fn provider_models_use_default_image_mime_types() {
        let p = make_provider("http://unused");
        let expected: Vec<String> = llm_core::types::DEFAULT_IMAGE_MIME_TYPES
            .iter()
            .map(|s| (*s).into())
            .collect();
        for model in p.models() {
            assert_eq!(
                model.attachment_types, expected,
                "model {} should use DEFAULT_IMAGE_MIME_TYPES",
                model.id
            );
        }
    }

    #[test]
    fn provider_needs_openai_key() {
        let p = make_provider("http://unused");
        assert_eq!(p.needs_key(), Some("openai"));
        assert_eq!(p.key_env_var(), Some("OPENAI_API_KEY"));
    }

    // --- Streaming integration test ---

    #[tokio::test]
    async fn streaming_response() {
        let server = MockServer::start().await;

        let sse_body = "\
data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o-mini\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n\
data: [DONE]\n\n";

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("authorization", "Bearer sk-test"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse_body),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Hi");
        let stream = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), true)
            .await
            .unwrap();

        let chunks: Vec<_> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();

        // Collect text
        let text: String = chunks
            .iter()
            .filter_map(|c| {
                if let Chunk::Text(t) = c {
                    Some(t.as_str())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(text, "Hello world");

        // Check usage
        let usage = chunks.iter().find_map(|c| {
            if let Chunk::Usage(u) = c {
                Some(u)
            } else {
                None
            }
        });
        assert!(usage.is_some());
        assert_eq!(usage.unwrap().input, Some(5));
        assert_eq!(usage.unwrap().output, Some(2));

        // Should end with Done
        assert!(matches!(chunks.last(), Some(Chunk::Done)));
    }

    // --- Non-streaming integration test ---

    #[tokio::test]
    async fn non_streaming_response() {
        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello world"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "total_tokens": 7
            }
        });

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(&body),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Hi");
        let stream = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), false)
            .await
            .unwrap();

        let chunks: Vec<_> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();

        let text: String = chunks
            .iter()
            .filter_map(|c| {
                if let Chunk::Text(t) = c {
                    Some(t.as_str())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(text, "Hello world");
    }

    // --- Error handling ---

    #[tokio::test]
    async fn missing_key_returns_error() {
        let provider = make_provider("http://unused");
        let prompt = Prompt::new("Hi");
        let result = provider
            .execute("gpt-4o-mini", &prompt, None, true)
            .await;
        assert!(result.is_err());
        if let Err(LlmError::NeedsKey(msg)) = result {
            assert!(msg.contains("llm keys set openai"));
        } else {
            panic!("expected NeedsKey error");
        }
    }

    #[tokio::test]
    async fn api_error_response() {
        let server = MockServer::start().await;

        let body = serde_json::json!({
            "error": {
                "message": "Incorrect API key provided",
                "type": "invalid_request_error",
                "code": "invalid_api_key"
            }
        });

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(401)
                    .set_body_json(&body),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Hi");
        let result = provider
            .execute("gpt-4o-mini", &prompt, Some("bad-key"), true)
            .await;
        assert!(result.is_err());
        if let Err(LlmError::HttpError { status, message }) = result {
            assert_eq!(status, 401);
            assert!(message.contains("Incorrect API key"));
        } else {
            panic!("expected HttpError");
        }
    }

    #[tokio::test]
    async fn http_429_returns_http_error() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(429)
                    .set_body_string("rate limited"),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Hi");
        let result = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), true)
            .await;
        match result {
            Err(ref e @ LlmError::HttpError { status, .. }) => {
                assert_eq!(status, 429);
                assert!(e.is_retryable());
            }
            _ => panic!("expected HttpError with status 429"),
        }
    }

    #[tokio::test]
    async fn http_500_returns_http_error() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(500)
                    .set_body_string("internal server error"),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Hi");
        let result = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), true)
            .await;
        match result {
            Err(ref e @ LlmError::HttpError { status, .. }) => {
                assert_eq!(status, 500);
                assert!(e.is_retryable());
            }
            _ => panic!("expected HttpError with status 500"),
        }
    }

    // --- Tool calling tests ---

    #[tokio::test]
    async fn streaming_single_tool_call() {
        let server = MockServer::start().await;

        let sse_body = "\
data: {\"id\":\"1\",\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"1\",\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"location\\\":\"}}]},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"1\",\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Paris\\\"}\"}}]},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"1\",\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n\
data: {\"id\":\"1\",\"model\":\"gpt-4o-mini\",\"choices\":[],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":20,\"total_tokens\":70}}\n\n\
data: [DONE]\n\n";

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse_body),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let tool = llm_core::Tool {
            name: "get_weather".into(),
            description: "Get weather".into(),
            input_schema: serde_json::json!({"type": "object", "properties": {"location": {"type": "string"}}}),
        };
        let prompt = Prompt::new("What's the weather in Paris?").with_tools(vec![tool]);
        let stream = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), true)
            .await
            .unwrap();

        let chunks: Vec<_> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();

        let tool_calls = llm_core::collect_tool_calls(&chunks);
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].name, "get_weather");
        assert_eq!(tool_calls[0].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(tool_calls[0].arguments, serde_json::json!({"location": "Paris"}));
    }

    #[tokio::test]
    async fn non_streaming_tool_call() {
        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"location\":\"Paris\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 20,
                "total_tokens": 70
            }
        });

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(&body),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("What's the weather?");
        let stream = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), false)
            .await
            .unwrap();

        let chunks: Vec<_> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();

        let tool_calls = llm_core::collect_tool_calls(&chunks);
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].name, "get_weather");
        assert_eq!(tool_calls[0].tool_call_id.as_deref(), Some("call_1"));
    }

    #[tokio::test]
    async fn request_includes_tools_when_prompt_has_tools() {
        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Hi"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
        });

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(&body),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let tool = llm_core::Tool {
            name: "test_tool".into(),
            description: "A test tool".into(),
            input_schema: serde_json::json!({"type": "object"}),
        };
        let prompt = Prompt::new("test").with_tools(vec![tool]);
        let _ = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), false)
            .await
            .unwrap();
        // Mock expectation verifies the request was made
    }

    // --- Structured output tests ---

    #[tokio::test]
    async fn non_streaming_schema_response() {
        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "{\"name\":\"John\",\"age\":30}"
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
        });

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(&body),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"]
        });
        let prompt = Prompt::new("Extract from: John is 30").with_schema(schema);
        let stream = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), false)
            .await
            .unwrap();

        let chunks: Vec<_> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();

        let text = llm_core::collect_text(&chunks);
        assert_eq!(text, "{\"name\":\"John\",\"age\":30}");
    }

    #[tokio::test]
    async fn extra_headers_sent_on_request() {
        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
        });

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("HTTP-Referer", "https://lit.app"))
            .and(header("X-Title", "Lit"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(&body),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = OpenAiProvider::with_extra_headers(
            &server.uri(),
            vec![
                ("HTTP-Referer".into(), "https://lit.app".into()),
                ("X-Title".into(), "Lit".into()),
            ],
        );
        let prompt = Prompt::new("Hi");
        let stream = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), false)
            .await
            .unwrap();

        let chunks: Vec<_> = stream.collect::<Vec<_>>().await;
        assert!(chunks.iter().any(|r| matches!(r, Ok(Chunk::Done))));
    }

    #[tokio::test]
    async fn non_streaming_response_with_array_content() {
        let server = MockServer::start().await;

        // Simulate an OpenAI-compatible gateway that returns content as an array
        let body = serde_json::json!({
            "id": "chatcmpl-arr",
            "object": "chat.completion",
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Hello from array"}]
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
        });

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(&body),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Hi");
        let stream = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), false)
            .await
            .unwrap();

        let chunks: Vec<_> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();

        let text = llm_core::collect_text(&chunks);
        assert_eq!(text, "Hello from array");
        assert!(matches!(chunks.last(), Some(Chunk::Done)));
    }

    #[tokio::test]
    async fn request_includes_image_parts_for_attachments() {
        use llm_core::types::{Attachment, AttachmentSource};

        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "chatcmpl-img",
            "object": "chat.completion",
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "I see a cat"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}
        });

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("authorization", "Bearer sk-test"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(&body),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Describe this image")
            .with_attachments(vec![Attachment {
                mime_type: Some("image/png".into()),
                source: AttachmentSource::Bytes(vec![0x89, 0x50, 0x4e, 0x47]),
            }]);
        let stream = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), false)
            .await
            .unwrap();

        // Consume the stream
        let _chunks: Vec<_> = stream.collect::<Vec<_>>().await;

        // Inspect the request that was sent to the server
        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        let req_body: serde_json::Value =
            serde_json::from_slice(&received[0].body).unwrap();

        // messages[0].content should be an array (Parts), not a string
        let content = &req_body["messages"][0]["content"];
        assert!(content.is_array(), "content should be array of parts, got: {content}");
        let parts = content.as_array().unwrap();

        // First part: text (OpenAI convention)
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[0]["text"], "Describe this image");

        // Second part: image_url with data URI
        assert_eq!(parts[1]["type"], "image_url");
        let url = parts[1]["image_url"]["url"].as_str().unwrap();
        assert!(url.starts_with("data:image/png;base64,"));
        assert!(url.len() > "data:image/png;base64,".len());
    }

    // --- Path attachment tests (spawn_blocking pre-resolution) ---

    #[tokio::test]
    async fn path_attachment_resolves_through_execute() {
        use llm_core::types::{Attachment, AttachmentSource};
        use std::io::Write;

        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "chatcmpl-path",
            "object": "chat.completion",
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "I see the image"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}
        });

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("authorization", "Bearer sk-test"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(&body),
            )
            .mount(&server)
            .await;

        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        let content = b"fake png data for path test";
        tmp.write_all(content).unwrap();
        tmp.flush().unwrap();

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Describe this image")
            .with_attachments(vec![Attachment {
                mime_type: Some("image/png".into()),
                source: AttachmentSource::Path(tmp.path().to_path_buf()),
            }]);
        let stream = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), false)
            .await
            .unwrap();

        let chunks: Vec<_> = stream
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();
        let text = llm_core::collect_text(&chunks);
        assert_eq!(text, "I see the image");

        // Verify the request body contains data URI, not a file path
        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        let req_body: serde_json::Value =
            serde_json::from_slice(&received[0].body).unwrap();
        let parts = req_body["messages"][0]["content"].as_array().unwrap();
        // Text part first, then image
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[1]["type"], "image_url");
        let url = parts[1]["image_url"]["url"].as_str().unwrap();
        assert!(url.starts_with("data:image/png;base64,"));
    }

    #[tokio::test]
    async fn path_attachment_missing_file_returns_io_error() {
        use llm_core::types::{Attachment, AttachmentSource};

        let server = MockServer::start().await;
        // No mock mounted -- request should never reach the server

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Describe")
            .with_attachments(vec![Attachment {
                mime_type: Some("image/png".into()),
                source: AttachmentSource::Path("/nonexistent/image.png".into()),
            }]);
        let result = provider
            .execute("gpt-4o-mini", &prompt, Some("sk-test"), false)
            .await;
        assert!(matches!(result, Err(LlmError::Io(_))));

        // Verify no request was sent
        let received = server.received_requests().await.unwrap();
        assert!(received.is_empty());
    }

    // --- Current models (GPT-6) ---

    #[test]
    fn provider_lists_gpt6_models() {
        let ids: Vec<String> = make_provider("http://unused")
            .models()
            .into_iter()
            .map(|m| m.id)
            .collect();
        for id in ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"] {
            assert!(ids.iter().any(|i| i == id), "{id} missing from {ids:?}");
        }
    }

    #[test]
    fn only_luna_supports_tools() {
        let with_tools: Vec<String> = make_provider("http://unused")
            .models()
            .into_iter()
            .filter(|m| m.supports_tools && m.id.starts_with("gpt-6"))
            .map(|m| m.id)
            .collect();
        assert_eq!(with_tools, ["gpt-6-luna"]);
    }

    async fn json_server(body: serde_json::Value) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&server)
            .await;
        server
    }

    /// A server that answers with one assistant message.
    async fn message_server(message: serde_json::Value, finish_reason: &str) -> MockServer {
        json_server(serde_json::json!({
            "id": "1",
            "model": "gpt-6-luna",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        }))
        .await
    }

    async fn ok_server() -> MockServer {
        message_server(serde_json::json!({"role": "assistant", "content": "ok"}), "stop").await
    }

    /// Run one request to completion and return its chunks.
    async fn run(server: &MockServer, model: &str, prompt: &Prompt, stream: bool) -> Vec<Chunk> {
        make_provider(&server.uri())
            .execute(model, prompt, Some("sk-test"), stream)
            .await
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
            .await
    }

    /// Send `prompt` and return the request body the server received.
    async fn sent_body(model: &str, prompt: &Prompt) -> serde_json::Value {
        let server = ok_server().await;
        run(&server, model, prompt, false).await;
        server.received_requests().await.unwrap()[0].body_json().unwrap()
    }

    #[tokio::test]
    async fn max_tokens_option_sent_as_max_completion_tokens() {
        let prompt = Prompt::new("Hi").with_option("max_tokens", serde_json::json!(50));
        for model in ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra", "gpt-6-unlisted"] {
            let body = sent_body(model, &prompt).await;
            assert_eq!(body["max_completion_tokens"], 50, "{model}");
            assert!(body.get("max_tokens").is_none(), "{model}");
        }
    }

    #[tokio::test]
    async fn whole_float_max_tokens_is_sent() {
        let prompt = Prompt::new("Hi").with_option("max_tokens", serde_json::json!(50.0));
        assert_eq!(sent_body("gpt-6-luna", &prompt).await["max_completion_tokens"], 50);
        assert_eq!(sent_body("qwen3-coder", &prompt).await["max_tokens"], 50);
    }

    #[test]
    fn validate_rejects_invalid_max_tokens() {
        let prompt = Prompt::new("Hi").with_option("max_tokens", serde_json::json!("lots"));
        let result = make_provider("http://unused").validate("gpt-6-luna", &prompt);
        assert!(matches!(result, Err(LlmError::Model(_))), "{result:?}");
    }

    #[tokio::test]
    async fn non_gpt6_models_keep_max_tokens() {
        let prompt = Prompt::new("Hi").with_option("max_tokens", serde_json::json!(50));
        for model in ["gpt-4o-mini", "qwen3-coder"] {
            let body = sent_body(model, &prompt).await;
            assert_eq!(body["max_tokens"], 50, "{model}");
            assert!(body.get("max_completion_tokens").is_none(), "{model}");
        }
    }

    fn prompt_with_tool() -> Prompt {
        Prompt::new("Weather?").with_tools(vec![llm_core::Tool {
            name: "get_weather".into(),
            description: "Get weather".into(),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
        }])
    }

    #[tokio::test]
    async fn luna_with_tools_sends_reasoning_effort_none() {
        let body = sent_body("gpt-6-luna", &prompt_with_tool()).await;
        assert_eq!(body["reasoning_effort"], "none");
    }

    #[tokio::test]
    async fn luna_without_tools_omits_reasoning_effort() {
        let body = sent_body("gpt-6-luna", &Prompt::new("Hi")).await;
        assert!(body.get("reasoning_effort").is_none());
    }

    #[test]
    fn validate_rejects_tools_on_terra_sol_astra() {
        let p = make_provider("http://unused");
        for model in ["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"] {
            let err = p.validate(model, &prompt_with_tool()).err().map(|e| e.to_string());
            assert_eq!(
                err,
                Some(format!(
                    "model error: {model} does not support tools over Chat Completions. \
                     Use gpt-6-luna, or see https://github.com/tlkahn/llm-rs/issues/2"
                ))
            );
            assert!(p.validate(model, &Prompt::new("Hi")).is_ok());
        }
        assert!(p.validate("gpt-6-luna", &prompt_with_tool()).is_ok());
    }

    #[tokio::test]
    async fn execute_rejects_tools_without_sending_request() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;

        let result = make_provider(&server.uri())
            .execute("gpt-6.2-sol", &prompt_with_tool(), Some("sk-test"), true)
            .await;

        assert!(matches!(result.err(), Some(LlmError::Model(_))));
        server.verify().await;
    }

    #[tokio::test]
    async fn unknown_model_with_tools_passes_through() {
        // Compatible endpoints serve models this crate does not list.
        let body = sent_body("qwen3-coder", &prompt_with_tool()).await;
        assert_eq!(body["model"], "qwen3-coder");
        assert_eq!(body["tools"][0]["function"]["name"], "get_weather");
        assert!(body.get("reasoning_effort").is_none());
    }

    #[tokio::test]
    async fn request_schema_is_closed() {
        let prompt = Prompt::new("Hi").with_schema(serde_json::json!({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {}}}
        }));
        let body = sent_body("gpt-6-luna", &prompt).await;
        let schema = &body["response_format"]["json_schema"]["schema"];
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(schema["properties"]["address"]["additionalProperties"], false);
    }

    #[tokio::test]
    async fn non_streaming_length_maps_to_max_tokens() {
        let message = serde_json::json!({"role": "assistant", "content": "cut"});
        let server = message_server(message, "length").await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), false).await;
        assert_eq!(collect_stop_reason(&chunks), Some(StopReason::MaxTokens));
    }

    /// An SSE body with one event per `(delta, finish_reason)` pair.
    fn sse_body(deltas: &[(serde_json::Value, Option<&str>)]) -> String {
        deltas
            .iter()
            .map(|(delta, finish_reason)| {
                let data = serde_json::json!({
                    "id": "1",
                    "model": "gpt-6-luna",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
                });
                format!("data: {data}\n\n")
            })
            .collect()
    }

    async fn body_server(body: String) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(body))
            .mount(&server)
            .await;
        server
    }

    /// A server that streams `deltas`, then `[DONE]`.
    async fn delta_server(deltas: &[(serde_json::Value, Option<&str>)]) -> MockServer {
        body_server(sse_body(deltas) + "data: [DONE]\n\n").await
    }

    /// Stream one reply and return every item, errors included.
    async fn stream_items(url: &str) -> Vec<llm_core::Result<Chunk>> {
        make_provider(url)
            .execute("gpt-6-luna", &Prompt::new("Hi"), Some("sk-test"), true)
            .await
            .unwrap()
            .collect()
            .await
    }

    #[tokio::test]
    async fn stream_ending_early_is_an_error() {
        let call = serde_json::json!({"tool_calls": [{
            "index": 0, "id": "call_1", "type": "function",
            "function": {"name": "get_weather", "arguments": ""}
        }]});
        let server = body_server(sse_body(&[(call, None)])).await;
        let items = stream_items(&server.uri()).await;
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(
            items[0].as_ref().unwrap_err().to_string(),
            "provider error: the stream ended before the reply was complete"
        );
    }

    #[tokio::test]
    async fn blank_finish_reason_does_not_complete_the_stream() {
        // Some servers send "" instead of null while the reply is running.
        let (call, _) = call_start(0, "call_1", "get_weather");
        let server = body_server(sse_body(&[(call, Some(""))])).await;
        let items = stream_items(&server.uri()).await;
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(
            items[0].as_ref().unwrap_err().to_string(),
            "provider error: the stream ended before the reply was complete"
        );
    }

    /// Stream `deltas` without `[DONE]` and expect the reply to be incomplete.
    async fn assert_incomplete(deltas: &[(serde_json::Value, Option<&str>)]) {
        let server = body_server(sse_body(deltas)).await;
        let items = stream_items(&server.uri()).await;
        assert_eq!(
            items.last().unwrap().as_ref().err().map(|e| e.to_string()).as_deref(),
            Some("provider error: the stream ended before the reply was complete"),
            "{items:?}"
        );
    }

    #[tokio::test]
    async fn tool_call_after_finish_reason_needs_a_new_end() {
        // Seen with LiteLLM.
        assert_incomplete(&[
            (serde_json::json!({}), Some("tool_calls")),
            call_start(0, "call_1", "first"),
        ])
        .await;
    }

    #[tokio::test]
    async fn text_after_finish_reason_needs_a_new_end() {
        for field in ["content", "refusal"] {
            assert_incomplete(&[
                (serde_json::json!({}), Some("stop")),
                (serde_json::json!({field: "Half an ans"}), None),
            ])
            .await;
        }
    }

    #[tokio::test]
    async fn early_length_reason_still_counts() {
        // `chain()` drops the cut-off call only if it sees this reason.
        let server = delta_server(&[
            (serde_json::json!({}), Some("length")),
            call_start(0, "call_1", "first"),
        ])
        .await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), true).await;
        assert_eq!(collect_stop_reason(&chunks), Some(StopReason::MaxTokens));
    }

    #[tokio::test]
    async fn trailing_usage_keeps_the_stream_complete() {
        let empty = serde_json::json!({"content": "", "refusal": null, "tool_calls": []});
        let usage = serde_json::json!({"id": "1", "model": "gpt-6-luna", "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}});
        let body = sse_body(&[
            (serde_json::json!({"content": "ok"}), None),
            (serde_json::json!({}), Some("stop")),
            (empty, None),
        ]) + &format!("data: {usage}\n\n");
        let server = body_server(body).await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), true).await;
        assert_eq!(chunks.last(), Some(&Chunk::Done));
    }

    #[tokio::test]
    async fn finish_reason_with_the_last_content_is_complete() {
        let deltas = [(serde_json::json!({"content": "ok"}), Some("stop"))];
        let server = body_server(sse_body(&deltas)).await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), true).await;
        assert_eq!(chunks.last(), Some(&Chunk::Done));
    }

    #[tokio::test]
    async fn blank_finish_reason_keeps_the_real_one() {
        let server = delta_server(&[
            (serde_json::json!({"content": "cut"}), None),
            (serde_json::json!({}), Some("length")),
            (serde_json::json!({}), Some("")),
        ])
        .await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), true).await;
        assert_eq!(collect_stop_reason(&chunks), Some(StopReason::MaxTokens));
    }

    #[tokio::test]
    async fn blank_finish_reason_is_not_reported() {
        let message = serde_json::json!({"role": "assistant", "content": "ok"});
        let server = message_server(message.clone(), "").await;
        let whole = run(&server, "gpt-6-luna", &Prompt::new("Hi"), false).await;
        let server = delta_server(&[(message, Some(""))]).await;
        let streamed = run(&server, "gpt-6-luna", &Prompt::new("Hi"), true).await;
        for chunks in [whole, streamed] {
            assert_eq!(llm_core::collect_text(&chunks), "ok");
            assert_eq!(collect_stop_reason(&chunks), None);
            assert_eq!(chunks.last(), Some(&Chunk::Done));
        }
    }

    /// A delta with a call's ID and name as well as arguments.
    fn call_header(
        index: u32,
        id: &str,
        name: &str,
        arguments: &str,
    ) -> (serde_json::Value, Option<&'static str>) {
        let delta = serde_json::json!({"tool_calls": [{
            "index": index, "id": id, "type": "function",
            "function": {"name": name, "arguments": arguments}
        }]});
        (delta, None)
    }

    /// The first delta of a call to `name`.
    fn call_start(index: u32, id: &str, name: &str) -> (serde_json::Value, Option<&'static str>) {
        call_header(index, id, name, "")
    }

    /// A delta that only carries arguments.
    fn call_args(index: u32, arguments: &str) -> (serde_json::Value, Option<&'static str>) {
        let delta = serde_json::json!({"tool_calls": [{
            "index": index, "function": {"arguments": arguments}
        }]});
        (delta, None)
    }

    /// Stream `deltas`, then a "tool_calls" finish, and return the tool calls.
    async fn streamed_calls(deltas: &[(serde_json::Value, Option<&str>)]) -> Vec<llm_core::ToolCall> {
        let mut deltas = deltas.to_vec();
        deltas.push((serde_json::json!({}), Some("tool_calls")));
        let server = delta_server(&deltas).await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), true).await;
        llm_core::collect_tool_calls(&chunks)
    }

    fn tool_call(id: &str, name: &str, arguments: serde_json::Value) -> llm_core::ToolCall {
        llm_core::ToolCall {
            name: name.into(),
            arguments,
            tool_call_id: Some(id.into()),
        }
    }

    #[tokio::test]
    async fn named_calls_sharing_an_index_stay_separate() {
        // Some compatible servers send index 0 for every call.
        let calls = streamed_calls(&[
            call_start(0, "call_1", "first"),
            call_args(0, r#"{"label":"A"}"#),
            call_start(0, "call_2", "second"),
            call_args(0, r#"{"label":"B"}"#),
        ])
        .await;
        assert_eq!(
            calls,
            vec![
                tool_call("call_1", "first", serde_json::json!({"label": "A"})),
                tool_call("call_2", "second", serde_json::json!({"label": "B"})),
            ]
        );
    }

    #[tokio::test]
    async fn interleaved_calls_keep_their_arguments() {
        let calls = streamed_calls(&[
            call_start(0, "call_1", "first"),
            call_start(1, "call_2", "second"),
            call_args(0, r#"{"label":"#),
            call_args(1, r#"{"label":"#),
            call_args(0, r#""A"}"#),
            call_args(1, r#""B"}"#),
        ])
        .await;
        assert_eq!(
            calls,
            vec![
                tool_call("call_1", "first", serde_json::json!({"label": "A"})),
                tool_call("call_2", "second", serde_json::json!({"label": "B"})),
            ]
        );
    }

    #[tokio::test]
    async fn repeated_id_and_name_continue_the_call() {
        // Some compatible servers send the header with every fragment.
        let calls = streamed_calls(&[
            call_header(0, "call_1", "first", r#"{"label":"#),
            call_header(0, "call_1", "first", r#""A"}"#),
        ])
        .await;
        assert_eq!(
            calls,
            vec![tool_call("call_1", "first", serde_json::json!({"label": "A"}))]
        );
    }

    #[tokio::test]
    async fn repeated_headers_sharing_an_index_stay_separate() {
        let calls = streamed_calls(&[
            call_header(0, "call_1", "first", r#"{"label":"#),
            call_header(0, "call_2", "second", r#"{"label":"B"}"#),
            call_header(0, "call_1", "first", r#""A"}"#),
        ])
        .await;
        assert_eq!(
            calls,
            vec![
                tool_call("call_1", "first", serde_json::json!({"label": "A"})),
                tool_call("call_2", "second", serde_json::json!({"label": "B"})),
            ]
        );
    }

    #[tokio::test]
    async fn calls_to_one_tool_sharing_an_index_stay_separate() {
        let calls = streamed_calls(&[
            call_header(0, "call_1", "first", r#"{"label":"A"}"#),
            call_header(0, "call_2", "first", r#"{"label":"B"}"#),
        ])
        .await;
        assert_eq!(
            calls,
            vec![
                tool_call("call_1", "first", serde_json::json!({"label": "A"})),
                tool_call("call_2", "first", serde_json::json!({"label": "B"})),
            ]
        );
    }

    #[tokio::test]
    async fn blank_name_continues_the_call() {
        // Azure OpenAI sends an empty name on later chunks.
        let calls = streamed_calls(&[
            call_start(0, "call_1", "first"),
            call_header(0, "", "", r#"{"label":"#),
            call_header(0, "", "", r#""A"}"#),
        ])
        .await;
        assert_eq!(
            calls,
            vec![tool_call("call_1", "first", serde_json::json!({"label": "A"}))]
        );
    }

    #[tokio::test]
    async fn arguments_with_an_id_go_to_that_call() {
        let calls = streamed_calls(&[
            call_start(0, "call_1", "first"),
            call_start(0, "call_2", "second"),
            call_header(0, "call_1", "", r#"{"label":"A"}"#),
        ])
        .await;
        assert_eq!(
            calls,
            vec![
                tool_call("call_1", "first", serde_json::json!({"label": "A"})),
                tool_call("call_2", "second", serde_json::json!({})),
            ]
        );
    }

    #[tokio::test]
    async fn arguments_with_an_unknown_id_are_an_error() {
        let server = delta_server(&[
            call_start(0, "call_1", "first"),
            call_header(0, "call_2", "", r#"{"label":"A"}"#),
            (serde_json::json!({}), Some("tool_calls")),
        ])
        .await;
        let items = stream_items(&server.uri()).await;
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(
            items[0].as_ref().unwrap_err().to_string(),
            "provider error: received arguments for an unknown tool call (index 0)"
        );
    }

    #[tokio::test]
    async fn id_before_the_name_is_kept() {
        // Seen with Azure OpenAI through LiteLLM.
        let id_only = serde_json::json!({"tool_calls": [{
            "index": 0, "id": "call_1", "type": "function"
        }]});
        let name_only = serde_json::json!({"tool_calls": [{
            "index": 0, "function": {"name": "first", "arguments": r#"{"label":"A"}"#}
        }]});
        let calls = streamed_calls(&[(id_only, None), (name_only, None)]).await;
        assert_eq!(
            calls,
            vec![tool_call("call_1", "first", serde_json::json!({"label": "A"}))]
        );
    }

    #[tokio::test]
    async fn arguments_before_the_name_are_kept() {
        let name_only = serde_json::json!({"tool_calls": [{
            "index": 0, "function": {"name": "first", "arguments": r#""A"}"#}
        }]});
        let calls = streamed_calls(&[
            call_header(0, "call_1", "", r#"{"label":"#),
            (name_only, None),
        ])
        .await;
        assert_eq!(
            calls,
            vec![tool_call("call_1", "first", serde_json::json!({"label": "A"}))]
        );
    }

    #[tokio::test]
    async fn id_after_the_name_is_kept() {
        let name_only = serde_json::json!({"tool_calls": [{
            "index": 0, "function": {"name": "first", "arguments": ""}
        }]});
        let calls = streamed_calls(&[
            (name_only, None),
            call_header(0, "call_1", "", r#"{"label":"A"}"#),
        ])
        .await;
        assert_eq!(
            calls,
            vec![tool_call("call_1", "first", serde_json::json!({"label": "A"}))]
        );
    }

    #[tokio::test]
    async fn split_headers_sharing_an_index_stay_separate() {
        let id_only = |id: &str| {
            let call = serde_json::json!({"index": 0, "id": id, "type": "function"});
            (serde_json::json!({"tool_calls": [call]}), None)
        };
        let name_only = |arguments: &str| {
            let function = serde_json::json!({"name": "first", "arguments": arguments});
            let call = serde_json::json!({"index": 0, "function": function});
            (serde_json::json!({"tool_calls": [call]}), None)
        };
        let calls = streamed_calls(&[
            id_only("call_1"),
            name_only(r#"{"label":"A"}"#),
            id_only("call_2"),
            name_only(r#"{"label":"B"}"#),
        ])
        .await;
        assert_eq!(
            calls,
            vec![
                tool_call("call_1", "first", serde_json::json!({"label": "A"})),
                tool_call("call_2", "first", serde_json::json!({"label": "B"})),
            ]
        );
    }

    #[tokio::test]
    async fn unnamed_call_without_arguments_is_ignored() {
        // Some servers open with an empty tool call.
        let calls = streamed_calls(&[
            call_header(1, "", "", ""),
            call_header(0, "call_1", "first", r#"{"label":"A"}"#),
        ])
        .await;
        assert_eq!(
            calls,
            vec![tool_call("call_1", "first", serde_json::json!({"label": "A"}))]
        );
    }

    #[tokio::test]
    async fn blank_id_is_passed_on() {
        // The tool result then carries the same blank ID instead of none.
        let calls = streamed_calls(&[call_start(0, "", "first")]).await;
        assert_eq!(calls, vec![tool_call("", "first", serde_json::json!({}))]);
    }

    #[tokio::test]
    async fn arguments_for_an_unknown_index_are_an_error() {
        let server = delta_server(&[
            call_start(0, "call_1", "first"),
            call_args(1, r#"{"label":"A"}"#),
            (serde_json::json!({}), Some("tool_calls")),
        ])
        .await;
        let items = stream_items(&server.uri()).await;
        assert_eq!(items.len(), 1, "{items:?}");
        assert_eq!(
            items[0].as_ref().unwrap_err().to_string(),
            "provider error: received arguments for an unknown tool call (index 1)"
        );
    }

    #[tokio::test]
    async fn finish_reason_without_done_is_complete() {
        let deltas = [
            (serde_json::json!({"content": "ok"}), None),
            (serde_json::json!({}), Some("stop")),
        ];
        let server = body_server(sse_body(&deltas)).await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), true).await;
        assert_eq!(
            chunks,
            vec![
                Chunk::Text("ok".into()),
                Chunk::Stop(StopReason::EndTurn),
                Chunk::Done,
            ]
        );
    }

    /// A server that promises more than `body`, then closes the connection.
    /// Returns its URL.
    fn dropping_server(body: String) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            // Read the whole request, or closing would reset the connection.
            let mut request = Vec::new();
            let mut buf = [0; 4096];
            while !request.ends_with(b"}") {
                let n = socket.read(&mut buf).unwrap();
                assert!(n > 0, "the request ended early");
                request.extend_from_slice(&buf[..n]);
            }
            let length = body.len() + 100;
            write!(socket, "HTTP/1.1 200 OK\r\ncontent-length: {length}\r\n\r\n{body}").unwrap();
        });
        url
    }

    #[tokio::test]
    async fn dropped_connection_gives_one_error() {
        let url = dropping_server(sse_body(&[(serde_json::json!({"content": "Hel"}), None)]));
        let items = stream_items(&url).await;
        assert_eq!(items.len(), 2, "{items:?}");
        assert!(matches!(&items[0], Ok(Chunk::Text(t)) if t == "Hel"), "{items:?}");
        assert!(matches!(&items[1], Err(LlmError::Provider(_))), "{items:?}");
    }

    #[tokio::test]
    async fn streaming_length_maps_to_max_tokens() {
        let server = delta_server(&[
            (serde_json::json!({"content": "cut"}), None),
            (serde_json::json!({}), Some("length")),
        ])
        .await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), true).await;
        assert_eq!(
            chunks,
            vec![
                Chunk::Text("cut".into()),
                Chunk::Stop(StopReason::MaxTokens),
                Chunk::Done,
            ]
        );
    }

    #[tokio::test]
    async fn content_filter_maps_to_refusal() {
        let message = serde_json::json!({"role": "assistant", "content": ""});
        let server = message_server(message, "content_filter").await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), false).await;
        assert_eq!(collect_stop_reason(&chunks), Some(StopReason::Refusal));
    }

    #[tokio::test]
    async fn non_streaming_refusal_text_is_shown_and_marked() {
        let message = serde_json::json!({
            "role": "assistant", "content": null, "refusal": "I can't help with that."
        });
        let server = message_server(message, "stop").await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), false).await;
        assert_eq!(llm_core::collect_text(&chunks), "I can't help with that.");
        assert_eq!(collect_stop_reason(&chunks), Some(StopReason::Refusal));
    }

    #[tokio::test]
    async fn streaming_refusal_text_is_shown_and_marked() {
        // The API reports a refusal in the delta but still finishes with "stop".
        let server = delta_server(&[
            (serde_json::json!({"refusal": "I can't "}), None),
            (serde_json::json!({"refusal": "help."}), None),
            (serde_json::json!({}), Some("stop")),
        ])
        .await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), true).await;
        assert_eq!(llm_core::collect_text(&chunks), "I can't help.");
        assert_eq!(collect_stop_reason(&chunks), Some(StopReason::Refusal));
    }

    #[tokio::test]
    async fn empty_refusal_is_not_a_refusal() {
        let message = serde_json::json!({"role": "assistant", "content": "ok", "refusal": ""});
        let server = message_server(message.clone(), "stop").await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), false).await;
        assert_eq!(collect_stop_reason(&chunks), Some(StopReason::EndTurn));

        let server = delta_server(&[(message, None), (serde_json::json!({}), Some("stop"))]).await;
        let chunks = run(&server, "gpt-6-luna", &Prompt::new("Hi"), true).await;
        assert_eq!(collect_stop_reason(&chunks), Some(StopReason::EndTurn));
    }

    #[test]
    fn official_provider_accepts_default_model() {
        let model = llm_core::Config::default().default_model;
        let result = make_provider("https://api.openai.com").validate(&model, &Prompt::new("Hi"));
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn validate_allows_removed_model_on_custom_url() {
        let p = make_provider("https://openrouter.ai/api");
        assert!(p.validate("gpt-4o", &Prompt::new("Hi")).is_ok());
    }
}
