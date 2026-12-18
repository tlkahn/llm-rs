use async_trait::async_trait;
use futures::{SinkExt, StreamExt};
use llm_core::stream::{Chunk, ResponseStream};
use llm_core::types::{ModelInfo, Prompt, Usage};
use llm_core::{LlmError, Provider, Result, StopReason};
use reqwest::Client;

use crate::messages::build_messages;
use crate::sse::SseParser;
use crate::types::{
    AnthropicTool, ErrorResponse, MessagesRequest, MessagesResponse, OutputConfig, OutputFormat,
    StreamEvent,
};

/// Generous because thinking counts toward the limit on the newer models.
const DEFAULT_MAX_TOKENS: u64 = 32_000;
const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Models that reject any `temperature` other than 1.
const FIXED_TEMPERATURE_MODELS: &[&str] = &[
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-fable-5-2",
];

/// `None` for a blank reason, which says nothing about why the reply ended, or
/// whether it did.
fn map_stop_reason(reason: &str) -> Option<StopReason> {
    if reason.trim().is_empty() {
        return None;
    }
    Some(match reason {
        // The reply is cut off just as it is at the output limit.
        "model_context_window_exceeded" => StopReason::MaxTokens,
        other => StopReason::from(other),
    })
}

pub struct AnthropicProvider {
    base_url: String,
    client: Client,
}

impl AnthropicProvider {
    pub fn new(base_url: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            client: Client::new(),
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl Provider for AnthropicProvider {
    fn id(&self) -> &str {
        "anthropic"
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
            "claude-haiku-5-5",
            "claude-sonnet-5-5",
            "claude-opus-5-5",
            "claude-fable-5-2",
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "claude-haiku-4-5",
        ]
        .into_iter()
        .map(|id| ModelInfo {
            id: id.into(),
            can_stream: true,
            supports_tools: true,
            supports_schema: true,
            attachment_types: image_types.clone(),
        })
        .collect()
    }

    fn needs_key(&self) -> Option<&str> {
        Some("anthropic")
    }

    fn key_env_var(&self) -> Option<&str> {
        Some("ANTHROPIC_API_KEY")
    }

    fn validate(&self, model: &str, prompt: &Prompt) -> Result<()> {
        llm_core::max_tokens_option(&prompt.options)?;
        if FIXED_TEMPERATURE_MODELS.contains(&model)
            && let Some(temperature) = prompt.options.get("temperature")
            && !temperature.is_null()
            && temperature.as_f64() != Some(1.0)
        {
            return Err(LlmError::Model(format!(
                "{model} only accepts temperature 1 (got {temperature}). \
                 Remove the temperature option."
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
                "No key found - set one with 'llm keys set anthropic' or export ANTHROPIC_API_KEY"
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

        let system = prompt
            .system
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());

        let max_tokens =
            llm_core::max_tokens_option(&prompt.options)?.unwrap_or(DEFAULT_MAX_TOKENS);

        // Convert llm_core::Tool -> AnthropicTool
        let tools: Option<Vec<AnthropicTool>> = if prompt.tools.is_empty() {
            None
        } else {
            Some(
                prompt
                    .tools
                    .iter()
                    .map(|t| AnthropicTool {
                        name: t.name.clone(),
                        description: t.description.clone(),
                        input_schema: t.input_schema.clone(),
                    })
                    .collect(),
            )
        };

        let schema = prompt.schema.as_ref().map(llm_core::close_schema).transpose()?;
        let output_config = schema.map(|schema| OutputConfig {
            format: OutputFormat {
                format_type: "json_schema".into(),
                schema,
            },
        });

        let request = MessagesRequest {
            model: model.to_string(),
            max_tokens,
            messages,
            system,
            stream: Some(stream),
            temperature: prompt.options.get("temperature").and_then(|v| v.as_f64()),
            tools,
            output_config,
        };

        let response = self
            .client
            .post(format!("{}/v1/messages", self.base_url))
            .header("x-api-key", key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .header("content-type", "application/json")
            .json(&request)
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
                let mut input_tokens: Option<u64> = None;
                // Claude streams tool input as deltas and starts the block with
                // `{}`. Some servers may put all of it in the block start.
                let mut start_input: Option<serde_json::Value> = None;
                // Cleared by later content, which the stop reason cannot cover.
                let mut stopped = false;
                let mut byte_stream = std::pin::pin!(byte_stream);

                while let Some(result) = byte_stream.next().await {
                    match result {
                        Ok(bytes) => {
                            parser.feed(&bytes);
                            while let Some(event) = parser.next_event() {
                                let ends_block = matches!(
                                    event,
                                    StreamEvent::ContentBlockStart { .. }
                                        | StreamEvent::ContentBlockStop { .. }
                                        | StreamEvent::MessageDelta { .. }
                                        | StreamEvent::MessageStop
                                );
                                if ends_block && let Some(input) = start_input.take() {
                                    let content = input.to_string();
                                    let _ = tx.send(Ok(Chunk::ToolCallDelta { content })).await;
                                }
                                match &event {
                                    StreamEvent::MessageStart { message } => {
                                        if let Some(usage) = &message.usage {
                                            input_tokens = Some(usage.input_tokens);
                                        }
                                    }
                                    StreamEvent::ContentBlockStart {
                                        content_block, ..
                                    } => {
                                        stopped = false;
                                        if content_block.block_type == "tool_use" {
                                            let name =
                                                content_block.name.clone().unwrap_or_default();
                                            let _ = tx
                                                .send(Ok(Chunk::ToolCallStart {
                                                    name,
                                                    id: content_block.id.clone(),
                                                }))
                                                .await;
                                            start_input = content_block
                                                .input
                                                .clone()
                                                .filter(|input| *input != serde_json::json!({}));
                                        }
                                    }
                                    StreamEvent::ContentBlockDelta { delta, .. } => {
                                        stopped = false;
                                        if delta.delta_type == "text_delta" {
                                            if let Some(text) = &delta.text
                                                && !text.is_empty()
                                            {
                                                let _ = tx
                                                    .send(Ok(Chunk::Text(text.clone())))
                                                    .await;
                                            }
                                        } else if delta.delta_type == "input_json_delta"
                                            && let Some(json) = &delta.partial_json
                                            && !json.is_empty()
                                        {
                                            start_input = None;
                                            let _ = tx
                                                .send(Ok(Chunk::ToolCallDelta {
                                                    content: json.clone(),
                                                }))
                                                .await;
                                        }
                                    }
                                    StreamEvent::MessageDelta { delta, usage } => {
                                        if let Some(usage) = usage {
                                            let _ = tx
                                                .send(Ok(Chunk::Usage(Usage {
                                                    input: input_tokens,
                                                    output: Some(usage.output_tokens),
                                                    details: None,
                                                })))
                                                .await;
                                        }
                                        if let Some(reason) =
                                            delta.stop_reason.as_deref().and_then(map_stop_reason)
                                        {
                                            stopped = true;
                                            let _ = tx.send(Ok(Chunk::Stop(reason))).await;
                                        }
                                    }
                                    _ => {}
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
                // A stop reason after all content is enough: some servers leave out
                // `message_stop`.
                let end = if stopped || parser.is_done() {
                    Ok(Chunk::Done)
                } else {
                    Err(LlmError::Provider(
                        "the stream ended before the reply was complete".into(),
                    ))
                };
                let _ = tx.send(end).await;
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
            let resp: MessagesResponse =
                serde_json::from_str(&body).map_err(|e| LlmError::Provider(e.to_string()))?;

            let mut chunks: Vec<std::result::Result<Chunk, LlmError>> = Vec::new();

            for block in &resp.content {
                match block.block_type.as_str() {
                    "text" => {
                        if let Some(text) = &block.text
                            && !text.is_empty()
                        {
                            chunks.push(Ok(Chunk::Text(text.clone())));
                        }
                    }
                    "tool_use" => {
                        chunks.push(Ok(Chunk::ToolCallStart {
                            name: block.name.clone().unwrap_or_default(),
                            id: block.id.clone(),
                        }));
                        if let Some(input) = &block.input {
                            chunks.push(Ok(Chunk::ToolCallDelta {
                                content: input.to_string(),
                            }));
                        }
                    }
                    _ => {}
                }
            }

            chunks.push(Ok(Chunk::Usage(Usage {
                input: Some(resp.usage.input_tokens),
                output: Some(resp.usage.output_tokens),
                details: None,
            })));

            if let Some(reason) = resp.stop_reason.as_deref().and_then(map_stop_reason) {
                chunks.push(Ok(Chunk::Stop(reason)));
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

    fn make_provider(base_url: &str) -> AnthropicProvider {
        AnthropicProvider::new(base_url)
    }

    // --- Unit tests ---

    #[test]
    fn provider_id_is_anthropic() {
        let p = make_provider("http://unused");
        assert_eq!(p.id(), "anthropic");
    }

    #[test]
    fn provider_lists_seven_models() {
        let models = make_provider("http://unused").models();
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "claude-haiku-5-5",
                "claude-sonnet-5-5",
                "claude-opus-5-5",
                "claude-fable-5-2",
                "claude-opus-4-6",
                "claude-sonnet-4-6",
                "claude-haiku-4-5",
            ]
        );
        for model in &models {
            assert!(model.can_stream);
            assert!(model.supports_tools);
            assert!(model.supports_schema);
        }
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
    fn provider_needs_anthropic_key() {
        let p = make_provider("http://unused");
        assert_eq!(p.needs_key(), Some("anthropic"));
        assert_eq!(p.key_env_var(), Some("ANTHROPIC_API_KEY"));
    }

    // --- Missing key ---

    #[tokio::test]
    async fn missing_key_returns_error() {
        let provider = make_provider("http://unused");
        let prompt = Prompt::new("Hi");
        let result = provider
            .execute("claude-sonnet-4-6", &prompt, None, true)
            .await;
        assert!(result.is_err());
        if let Err(LlmError::NeedsKey(msg)) = result {
            assert!(msg.contains("llm keys set anthropic"));
        } else {
            panic!("expected NeedsKey error");
        }
    }

    // --- Non-streaming integration test ---

    #[tokio::test]
    async fn non_streaming_response() {
        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [
                {"type": "text", "text": "Hello world"}
            ],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 5,
                "output_tokens": 2
            }
        });

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-test"))
            .and(header("anthropic-version", "2023-06-01"))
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
            .execute("claude-sonnet-4-6", &prompt, Some("sk-test"), false)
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

    // --- Streaming integration test ---

    fn make_anthropic_sse_body() -> String {
        format!(
            "\
event: message_start\n\
data: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-6\",\"usage\":{{\"input_tokens\":5,\"output_tokens\":0}}}}}}\n\n\
event: content_block_start\n\
data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n\
event: content_block_delta\n\
data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"Hello\"}}}}\n\n\
event: content_block_delta\n\
data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\" world\"}}}}\n\n\
event: content_block_stop\n\
data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n\
event: message_delta\n\
data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}},\"usage\":{{\"output_tokens\":2}}}}\n\n\
event: message_stop\n\
data: {{\"type\":\"message_stop\"}}\n\n"
        )
    }

    #[tokio::test]
    async fn streaming_response() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-test"))
            .and(header("anthropic-version", "2023-06-01"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(make_anthropic_sse_body()),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Hi");
        let stream = provider
            .execute("claude-sonnet-4-6", &prompt, Some("sk-test"), true)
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

    // --- API error ---

    #[tokio::test]
    async fn api_error_response() {
        let server = MockServer::start().await;

        let body = serde_json::json!({
            "type": "error",
            "error": {
                "type": "authentication_error",
                "message": "invalid x-api-key"
            }
        });

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(401).set_body_json(&body))
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Hi");
        let result = provider
            .execute("claude-sonnet-4-6", &prompt, Some("bad-key"), true)
            .await;
        assert!(result.is_err());
        if let Err(LlmError::HttpError { status, message }) = result {
            assert_eq!(status, 401);
            assert!(message.contains("invalid x-api-key"));
        } else {
            panic!("expected HttpError");
        }
    }

    #[tokio::test]
    async fn http_429_returns_http_error() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(429)
                    .set_body_string("rate limited"),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Hi");
        let result = provider
            .execute("claude-sonnet-4-6", &prompt, Some("sk-test"), true)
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
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(500)
                    .set_body_string("internal server error"),
            )
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Hi");
        let result = provider
            .execute("claude-sonnet-4-6", &prompt, Some("sk-test"), true)
            .await;
        match result {
            Err(ref e @ LlmError::HttpError { status, .. }) => {
                assert_eq!(status, 500);
                assert!(e.is_retryable());
            }
            _ => panic!("expected HttpError with status 500"),
        }
    }

    // --- System prompt in request body ---

    #[tokio::test]
    async fn system_prompt_is_top_level() {
        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "OK"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 1}
        });

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_json(&body),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = make_provider(&server.uri());
        let prompt = Prompt::new("Hi").with_system("Be brief.");
        let _stream = provider
            .execute("claude-sonnet-4-6", &prompt, Some("sk-test"), false)
            .await
            .unwrap();

        // Verify the request was made (mock expectation passes)
        // The system prompt should be in the top-level field, not in messages.
        // We verify by checking build_messages only produces user messages.
        let messages = build_messages(&prompt).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, "user");
    }

    // --- Request helpers ---

    async fn json_server(body: serde_json::Value) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&server)
            .await;
        server
    }

    /// A server that answers with one assistant message.
    async fn message_server(content: serde_json::Value, stop_reason: &str) -> MockServer {
        json_server(serde_json::json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "usage": {"input_tokens": 1, "output_tokens": 1}
        }))
        .await
    }

    async fn ok_server() -> MockServer {
        message_server(serde_json::json!([{"type": "text", "text": "ok"}]), "end_turn").await
    }

    /// An SSE body with `message_start` followed by `events`.
    fn sse_body(events: &[serde_json::Value]) -> String {
        let start = serde_json::json!({"type": "message_start", "message": {
            "id": "msg_1",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "usage": {"input_tokens": 5, "output_tokens": 0}
        }});
        std::iter::once(&start)
            .chain(events)
            .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
            .collect()
    }

    async fn body_server(body: String) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_string(body))
            .mount(&server)
            .await;
        server
    }

    /// A server that streams `events` between `message_start` and `message_stop`.
    async fn sse_server(events: &[serde_json::Value]) -> MockServer {
        let stop = serde_json::json!({"type": "message_stop"});
        body_server(sse_body(&[events, &[stop]].concat())).await
    }

    fn block_start(block: serde_json::Value) -> serde_json::Value {
        serde_json::json!({"type": "content_block_start", "index": 0, "content_block": block})
    }

    fn block_delta(delta: serde_json::Value) -> serde_json::Value {
        serde_json::json!({"type": "content_block_delta", "index": 0, "delta": delta})
    }

    fn text_delta(text: &str) -> serde_json::Value {
        block_delta(serde_json::json!({"type": "text_delta", "text": text}))
    }

    fn message_delta(stop_reason: &str) -> serde_json::Value {
        serde_json::json!({
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason},
            "usage": {"output_tokens": 2}
        })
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

    // --- max_tokens ---

    #[tokio::test]
    async fn default_max_tokens_is_32000() {
        let body = sent_body("claude-haiku-5-5", &Prompt::new("Hi")).await;
        assert_eq!(body["max_tokens"], 32000);
    }

    #[tokio::test]
    async fn whole_float_max_tokens_is_sent() {
        let prompt = Prompt::new("Hi").with_option("max_tokens", serde_json::json!(50.0));
        assert_eq!(sent_body("claude-haiku-5-5", &prompt).await["max_tokens"], 50);
    }

    #[test]
    fn validate_rejects_invalid_max_tokens() {
        let prompt = Prompt::new("Hi").with_option("max_tokens", serde_json::json!("lots"));
        let result = make_provider("http://unused").validate("claude-haiku-5-5", &prompt);
        assert!(matches!(result, Err(LlmError::Model(_))), "{result:?}");
    }

    #[tokio::test]
    async fn max_tokens_option_overrides_default() {
        let prompt = Prompt::new("Hi").with_option("max_tokens", serde_json::json!(50));
        let body = sent_body("claude-haiku-5-5", &prompt).await;
        assert_eq!(body["max_tokens"], 50);
    }

    // --- Temperature check ---

    const NEW_MODELS: [&str; 4] =
        ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"];

    fn prompt_with_temperature(value: serde_json::Value) -> Prompt {
        Prompt::new("Hi").with_option("temperature", value)
    }

    #[test]
    fn validate_rejects_temperature_on_new_models() {
        let p = make_provider("http://unused");
        for model in NEW_MODELS {
            let result = p.validate(model, &prompt_with_temperature(serde_json::json!(0.5)));
            assert!(matches!(result, Err(LlmError::Model(_))), "{model}: {result:?}");
            assert_eq!(
                result.unwrap_err().to_string(),
                format!(
                    "model error: {model} only accepts temperature 1 (got 0.5). \
                     Remove the temperature option."
                )
            );
        }
    }

    #[test]
    fn validate_rejects_non_numeric_temperature() {
        let p = make_provider("http://unused");
        let result =
            p.validate("claude-haiku-5-5", &prompt_with_temperature(serde_json::json!("hot")));
        assert!(matches!(result, Err(LlmError::Model(_))), "{result:?}");
    }

    #[test]
    fn validate_allows_temperature_one_on_new_models() {
        let p = make_provider("http://unused");
        for model in NEW_MODELS {
            for value in [serde_json::json!(1), serde_json::json!(1.0)] {
                let result = p.validate(model, &prompt_with_temperature(value));
                assert!(result.is_ok(), "{model}: {result:?}");
            }
        }
    }

    #[test]
    fn validate_allows_any_temperature_on_older_models() {
        let p = make_provider("http://unused");
        for model in ["claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5"] {
            let result = p.validate(model, &prompt_with_temperature(serde_json::json!(0.5)));
            assert!(result.is_ok(), "{model}: {result:?}");
        }
    }

    #[test]
    fn validate_treats_null_temperature_as_unset() {
        let p = make_provider("http://unused");
        let result =
            p.validate("claude-haiku-5-5", &prompt_with_temperature(serde_json::Value::Null));
        assert!(result.is_ok(), "{result:?}");
    }

    #[tokio::test]
    async fn execute_rejects_temperature_without_sending_request() {
        let server = ok_server().await;
        let result = make_provider(&server.uri())
            .execute(
                "claude-opus-5-5",
                &prompt_with_temperature(serde_json::json!(0.5)),
                Some("sk-test"),
                false,
            )
            .await;
        assert_eq!(server.received_requests().await.unwrap().len(), 0);
        assert!(matches!(result.err(), Some(LlmError::Model(_))));
    }

    // --- Streams that end early ---

    #[tokio::test]
    async fn stop_reason_without_message_stop_is_complete() {
        let server =
            body_server(sse_body(&[text_delta("ok"), message_delta("end_turn")])).await;
        let chunks = run(&server, "claude-haiku-5-5", &Prompt::new("Hi"), true).await;
        assert_eq!(llm_core::collect_text(&chunks), "ok");
        assert_eq!(chunks.last(), Some(&Chunk::Done));
    }

    /// Stream `events` without `message_stop` and expect the reply to be
    /// incomplete. Returns the items before the error.
    async fn assert_incomplete(events: &[serde_json::Value]) -> Vec<llm_core::Result<Chunk>> {
        let server = body_server(sse_body(events)).await;
        let mut items: Vec<_> = make_provider(&server.uri())
            .execute("claude-haiku-5-5", &Prompt::new("Hi"), Some("sk-test"), true)
            .await
            .unwrap()
            .collect()
            .await;

        let last = items.pop().unwrap();
        assert_eq!(
            last.as_ref().err().map(|e| e.to_string()).as_deref(),
            Some("provider error: the stream ended before the reply was complete"),
            "{items:?}, then {last:?}"
        );
        items
    }

    #[tokio::test]
    async fn blank_stop_reason_does_not_complete_the_stream() {
        let items = assert_incomplete(&[text_delta("Hel"), message_delta("")]).await;
        let stops = items.iter().filter(|i| matches!(i, Ok(Chunk::Stop(_)))).count();
        assert_eq!(stops, 0, "{items:?}");
    }

    #[tokio::test]
    async fn block_after_stop_reason_needs_a_new_end() {
        let call = serde_json::json!({
            "type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}
        });
        assert_incomplete(&[message_delta("tool_use"), block_start(call)]).await;
    }

    #[tokio::test]
    async fn delta_after_stop_reason_needs_a_new_end() {
        let block = block_start(serde_json::json!({"type": "text", "text": ""}));
        assert_incomplete(&[block, message_delta("end_turn"), text_delta("Half an ans")]).await;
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
        let url = dropping_server(sse_body(&[text_delta("Hel")]));
        let items: Vec<_> = make_provider(&url)
            .execute("claude-haiku-5-5", &Prompt::new("Hi"), Some("sk-test"), true)
            .await
            .unwrap()
            .collect()
            .await;

        assert_eq!(items.len(), 2, "{items:?}");
        assert!(matches!(&items[0], Ok(Chunk::Text(t)) if t == "Hel"), "{items:?}");
        assert!(matches!(&items[1], Err(LlmError::Provider(_))), "{items:?}");
    }

    // --- Stop reasons ---

    #[tokio::test]
    async fn non_streaming_max_tokens_is_reported() {
        let content = serde_json::json!([{"type": "text", "text": "cut"}]);
        let server = message_server(content, "max_tokens").await;
        let chunks = run(&server, "claude-haiku-5-5", &Prompt::new("Hi"), false).await;
        assert_eq!(collect_stop_reason(&chunks), Some(StopReason::MaxTokens));
    }

    #[tokio::test]
    async fn streaming_max_tokens_is_reported() {
        let server = sse_server(&[text_delta("cut"), message_delta("max_tokens")]).await;
        let chunks = run(&server, "claude-haiku-5-5", &Prompt::new("Hi"), true).await;
        assert_eq!(
            chunks,
            vec![
                Chunk::Text("cut".into()),
                Chunk::Usage(Usage { input: Some(5), output: Some(2), details: None }),
                Chunk::Stop(StopReason::MaxTokens),
                Chunk::Done,
            ]
        );
    }

    #[tokio::test]
    async fn streaming_stop_without_usage_is_reported() {
        let delta = serde_json::json!({
            "type": "message_delta", "delta": {"stop_reason": "end_turn"}
        });
        let server = sse_server(&[text_delta("ok"), delta]).await;
        let chunks = run(&server, "claude-haiku-5-5", &Prompt::new("Hi"), true).await;
        assert_eq!(collect_stop_reason(&chunks), Some(StopReason::EndTurn));
    }

    /// The stop reason each response path reports: `[non-streaming, streaming]`.
    async fn reported_stop_reasons(stop_reason: &str) -> [Option<StopReason>; 2] {
        let prompt = Prompt::new("Hi");
        let server = message_server(serde_json::json!([]), stop_reason).await;
        let whole = run(&server, "claude-haiku-5-5", &prompt, false).await;
        let server = sse_server(&[message_delta(stop_reason)]).await;
        let streamed = run(&server, "claude-haiku-5-5", &prompt, true).await;
        [collect_stop_reason(&whole), collect_stop_reason(&streamed)]
    }

    #[tokio::test]
    async fn context_window_exceeded_maps_to_max_tokens() {
        assert_eq!(
            reported_stop_reasons("model_context_window_exceeded").await,
            [Some(StopReason::MaxTokens), Some(StopReason::MaxTokens)]
        );
    }

    #[tokio::test]
    async fn blank_stop_reason_is_not_reported() {
        assert_eq!(reported_stop_reasons("").await, [None, None]);
    }

    #[tokio::test]
    async fn refusal_is_reported() {
        assert_eq!(
            reported_stop_reasons("refusal").await,
            [Some(StopReason::Refusal), Some(StopReason::Refusal)]
        );
    }

    #[tokio::test]
    async fn non_streaming_thinking_blocks_are_ignored() {
        let content = serde_json::json!([
            {"type": "thinking", "thinking": "hmm", "signature": "sig"},
            {"type": "text", "text": "ok"}
        ]);
        let server = message_server(content, "end_turn").await;
        let chunks = run(&server, "claude-haiku-5-5", &Prompt::new("Hi"), false).await;
        assert_eq!(
            chunks,
            vec![
                Chunk::Text("ok".into()),
                Chunk::Usage(Usage { input: Some(1), output: Some(1), details: None }),
                Chunk::Stop(StopReason::EndTurn),
                Chunk::Done,
            ]
        );
    }

    #[tokio::test]
    async fn streaming_thinking_blocks_are_ignored() {
        let server = sse_server(&[
            block_start(serde_json::json!({"type": "thinking", "thinking": "", "signature": ""})),
            block_delta(serde_json::json!({"type": "thinking_delta", "thinking": "hmm"})),
            block_delta(serde_json::json!({"type": "signature_delta", "signature": "sig"})),
            block_start(serde_json::json!({"type": "text", "text": ""})),
            text_delta("ok"),
            message_delta("end_turn"),
        ])
        .await;
        let chunks = run(&server, "claude-haiku-5-5", &Prompt::new("Hi"), true).await;
        assert_eq!(
            chunks,
            vec![
                Chunk::Text("ok".into()),
                Chunk::Usage(Usage { input: Some(5), output: Some(2), details: None }),
                Chunk::Stop(StopReason::EndTurn),
                Chunk::Done,
            ]
        );
    }

    // --- Tool calling tests ---

    #[tokio::test]
    async fn streaming_tool_call() {
        let server = MockServer::start().await;

        let sse_body = "\
event: message_start\n\
data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-6\",\"usage\":{\"input_tokens\":50,\"output_tokens\":0}}}\n\n\
event: content_block_start\n\
data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_weather\",\"input\":{}}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"location\\\":\"}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"Paris\\\"}\"}}\n\n\
event: content_block_stop\n\
data: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\n\
data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":30}}\n\n\
event: message_stop\n\
data: {\"type\":\"message_stop\"}\n\n";

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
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
            .execute("claude-sonnet-4-6", &prompt, Some("sk-test"), true)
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
        assert_eq!(tool_calls[0].tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(tool_calls[0].arguments, serde_json::json!({"location": "Paris"}));
    }

    /// Stream `events`, then a "tool_use" stop, and return the tool calls.
    async fn streamed_calls(events: &[serde_json::Value]) -> Vec<llm_core::ToolCall> {
        let server = sse_server(&[events, &[message_delta("tool_use")]].concat()).await;
        let chunks = run(&server, "claude-haiku-5-5", &Prompt::new("Hi"), true).await;
        llm_core::collect_tool_calls(&chunks)
    }

    fn call_start(id: &str, input: serde_json::Value) -> serde_json::Value {
        block_start(serde_json::json!({
            "type": "tool_use", "id": id, "name": "get_weather", "input": input
        }))
    }

    fn block_stop() -> serde_json::Value {
        serde_json::json!({"type": "content_block_stop", "index": 0})
    }

    #[tokio::test]
    async fn input_in_the_block_start_is_kept() {
        let input = serde_json::json!({"city": "Paris"});
        let calls = streamed_calls(&[call_start("toolu_1", input.clone()), block_stop()]).await;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, input);
    }

    #[tokio::test]
    async fn deltas_replace_the_input_in_the_block_start() {
        let calls = streamed_calls(&[
            call_start("toolu_1", serde_json::json!({"city": "Paris"})),
            serde_json::json!({"type": "ping"}),
            block_delta(serde_json::json!({
                "type": "input_json_delta", "partial_json": r#"{"city": "Rome"}"#
            })),
            block_stop(),
        ])
        .await;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, serde_json::json!({"city": "Rome"}));
    }

    #[tokio::test]
    async fn inputs_in_two_block_starts_stay_separate() {
        // The blocks are not closed, so the next start has to end the first.
        let calls = streamed_calls(&[
            call_start("toolu_1", serde_json::json!({"city": "Paris"})),
            call_start("toolu_2", serde_json::json!({"city": "Rome"})),
        ])
        .await;
        let cities: Vec<_> = calls.iter().map(|call| &call.arguments["city"]).collect();
        assert_eq!(cities, ["Paris", "Rome"]);
    }

    #[tokio::test]
    async fn non_streaming_tool_call() {
        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [{
                "type": "tool_use",
                "id": "toolu_1",
                "name": "get_weather",
                "input": {"location": "Paris"}
            }],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 50, "output_tokens": 30}
        });

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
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
            .execute("claude-sonnet-4-6", &prompt, Some("sk-test"), false)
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
        assert_eq!(tool_calls[0].tool_call_id.as_deref(), Some("toolu_1"));
    }

    #[tokio::test]
    async fn request_includes_tools_when_prompt_has_tools() {
        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "Hi"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 1}
        });

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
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
            description: "A test".into(),
            input_schema: serde_json::json!({"type": "object"}),
        };
        let prompt = Prompt::new("test").with_tools(vec![tool]);
        let _ = provider
            .execute("claude-sonnet-4-6", &prompt, Some("sk-test"), false)
            .await
            .unwrap();
    }

    // --- Structured output requests ---

    fn person_schema() -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
            "additionalProperties": false
        })
    }

    #[tokio::test]
    async fn schema_sent_as_output_config_format() {
        let prompt = Prompt::new("John is 30").with_schema(person_schema());
        let body = sent_body("claude-haiku-5-5", &prompt).await;
        assert_eq!(
            body["output_config"],
            serde_json::json!({"format": {"type": "json_schema", "schema": person_schema()}})
        );
    }

    #[tokio::test]
    async fn schema_request_has_no_forced_tool() {
        let prompt = Prompt::new("John is 30").with_schema(person_schema());
        let body = sent_body("claude-haiku-5-5", &prompt).await;
        assert_eq!(body.get("tools"), None);
        assert_eq!(body.get("tool_choice"), None);
    }

    fn weather_tool() -> llm_core::Tool {
        llm_core::Tool {
            name: "get_weather".into(),
            description: "Get weather".into(),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
        }
    }

    #[tokio::test]
    async fn schema_and_tools_are_sent_together() {
        let prompt = Prompt::new("Weather?")
            .with_schema(person_schema())
            .with_tools(vec![weather_tool()]);
        let body = sent_body("claude-haiku-5-5", &prompt).await;
        let names: Vec<&str> = body["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["get_weather"]);
        assert_eq!(body["output_config"]["format"]["schema"], person_schema());
    }

    #[tokio::test]
    async fn request_schema_is_closed() {
        let prompt = Prompt::new("Hi").with_schema(serde_json::json!({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {}}}
        }));
        let body = sent_body("claude-haiku-5-5", &prompt).await;
        let schema = &body["output_config"]["format"]["schema"];
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(schema["properties"]["address"]["additionalProperties"], false);
    }

    #[tokio::test]
    async fn open_schema_is_rejected_without_sending_request() {
        let server = ok_server().await;
        let prompt = Prompt::new("Hi").with_schema(serde_json::json!({
            "type": "object",
            "additionalProperties": true
        }));
        let result = make_provider(&server.uri())
            .execute("claude-haiku-5-5", &prompt, Some("sk-test"), false)
            .await;
        assert_eq!(server.received_requests().await.unwrap().len(), 0);
        assert!(matches!(result.err(), Some(LlmError::Config(_))));
    }

    // --- Structured output tests ---

    #[tokio::test]
    async fn non_streaming_schema_response() {
        let json = r#"{"name":"John","age":30}"#;
        let content = serde_json::json!([{"type": "text", "text": json}]);
        let server = message_server(content, "end_turn").await;
        let prompt = Prompt::new("John is 30").with_schema(person_schema());
        let chunks = run(&server, "claude-haiku-5-5", &prompt, false).await;
        assert_eq!(llm_core::collect_text(&chunks), json);
        assert!(llm_core::collect_tool_calls(&chunks).is_empty());
    }

    #[tokio::test]
    async fn streaming_schema_response() {
        let server = sse_server(&[
            block_start(serde_json::json!({"type": "text", "text": ""})),
            text_delta(r#"{"name":"#),
            text_delta(r#""John","age":30}"#),
            message_delta("end_turn"),
        ])
        .await;
        let prompt = Prompt::new("John is 30").with_schema(person_schema());
        let chunks = run(&server, "claude-haiku-5-5", &prompt, true).await;
        assert_eq!(llm_core::collect_text(&chunks), r#"{"name":"John","age":30}"#);
        assert!(llm_core::collect_tool_calls(&chunks).is_empty());
    }

    #[tokio::test]
    async fn request_includes_image_blocks_for_attachments() {
        use llm_core::types::{Attachment, AttachmentSource};

        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "msg_img",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "I see a cat"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 100, "output_tokens": 5}
        });

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-test"))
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
            .execute("claude-sonnet-4-6", &prompt, Some("sk-test"), false)
            .await
            .unwrap();

        // Consume the stream
        let _chunks: Vec<_> = stream.collect::<Vec<_>>().await;

        // Inspect the request that was sent to the server
        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        let req_body: serde_json::Value =
            serde_json::from_slice(&received[0].body).unwrap();

        // messages[0].content should be an array (Blocks), not a string
        let content = &req_body["messages"][0]["content"];
        assert!(content.is_array(), "content should be array of blocks, got: {content}");
        let blocks = content.as_array().unwrap();

        // First block: image
        assert_eq!(blocks[0]["type"], "image");
        assert_eq!(blocks[0]["source"]["type"], "base64");
        assert_eq!(blocks[0]["source"]["media_type"], "image/png");
        // Verify base64 data is present and non-empty
        assert!(!blocks[0]["source"]["data"].as_str().unwrap().is_empty());

        // Second block: text
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[1]["text"], "Describe this image");
    }

    // --- Path attachment tests (spawn_blocking pre-resolution) ---

    #[tokio::test]
    async fn path_attachment_resolves_through_execute() {
        use llm_core::types::{Attachment, AttachmentSource};
        use std::io::Write;

        let server = MockServer::start().await;

        let body = serde_json::json!({
            "id": "msg_path",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "I see the image"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 100, "output_tokens": 5}
        });

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-test"))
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
            .execute("claude-sonnet-4-6", &prompt, Some("sk-test"), false)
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

        // Verify the request body contains base64 data, not a file path
        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        let req_body: serde_json::Value =
            serde_json::from_slice(&received[0].body).unwrap();
        let content = &req_body["messages"][0]["content"];
        assert!(content.is_array());
        let blocks = content.as_array().unwrap();
        assert_eq!(blocks[0]["type"], "image");
        assert_eq!(blocks[0]["source"]["type"], "base64");
        assert!(!blocks[0]["source"]["data"].as_str().unwrap().is_empty());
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
            .execute("claude-sonnet-4-6", &prompt, Some("sk-test"), false)
            .await;
        assert!(matches!(result, Err(LlmError::Io(_))));

        // Verify no request was sent
        let received = server.received_requests().await.unwrap();
        assert!(received.is_empty());
    }
}
