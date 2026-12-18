use async_trait::async_trait;
use futures::StreamExt;
use serde::{Deserialize, Serialize};

use crate::error::LlmError;
use crate::provider::Provider;
use crate::stream::{
    Chunk, StopReason, collect_stop_reason, collect_text, collect_usage, try_collect_tool_calls,
};
use crate::types::{Message, Prompt, Role, Tool, ToolCall, ToolResult, Usage};

/// Trait for executing tool calls. Implement this to provide tool execution logic.
///
/// On `wasm32`, the `Send + Sync` bound is dropped so executors may hold
/// non-`Send` host types like `js_sys::Function`.
#[cfg(not(target_arch = "wasm32"))]
#[async_trait]
pub trait ToolExecutor: Send + Sync {
    async fn execute(&self, call: &ToolCall) -> ToolResult;
}

#[cfg(target_arch = "wasm32")]
#[async_trait(?Send)]
pub trait ToolExecutor {
    async fn execute(&self, call: &ToolCall) -> ToolResult;
}

/// Configuration for parallel tool dispatch within a single chain iteration.
///
/// When multiple tool calls are emitted in one turn, they are dispatched
/// concurrently by default (tool work is almost entirely I/O-bound, so this
/// collapses N serial latencies into ~1). Order of `tool_results` is preserved
/// regardless of the dispatch strategy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallelConfig {
    /// If false, tool calls within a single iteration are executed sequentially.
    pub enabled: bool,
    /// Optional cap on the number of tool calls dispatched concurrently.
    /// `None` = unlimited. `Some(n)` uses a bounded `buffered(n)` stream.
    pub max_concurrent: Option<usize>,
}

impl Default for ParallelConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_concurrent: None,
        }
    }
}

/// Run a tool call, if the prompt offered that tool.
///
/// The name comes from the model, and an executor may know more tools than the
/// user enabled. An unknown name is an error for the model and not for the
/// chain, so that the model can correct itself.
async fn execute_offered(
    executor: &dyn ToolExecutor,
    offered: &[Tool],
    call: &ToolCall,
) -> ToolResult {
    if offered.iter().any(|tool| tool.name == call.name) {
        return executor.execute(call).await;
    }
    ToolResult {
        name: call.name.clone(),
        output: String::new(),
        tool_call_id: call.tool_call_id.clone(),
        error: Some(format!("unknown tool: {}", call.name)),
    }
}

/// Dispatch a batch of tool calls, returning results in input order.
async fn dispatch_tools(
    executor: &dyn ToolExecutor,
    offered: &[Tool],
    calls: &[ToolCall],
    parallel: &ParallelConfig,
) -> Vec<ToolResult> {
    // Sequential fast path: disabled or trivially single-call.
    if !parallel.enabled || calls.len() <= 1 {
        let mut out = Vec::with_capacity(calls.len());
        for call in calls {
            out.push(execute_offered(executor, offered, call).await);
        }
        return out;
    }

    // Eagerly collect the per-call futures into a Vec. This is the reliable
    // way to pacify the borrow checker: `stream::iter(calls.iter()).map(|c|
    // executor.execute(c)).buffered(n)` trips the elided lifetimes inside
    // the async_trait-returned boxed future. Collecting first puts all
    // borrows under a single lifetime tied to the enclosing `async fn`.
    let futs: Vec<_> = calls.iter().map(|c| execute_offered(executor, offered, c)).collect();
    match parallel.max_concurrent {
        Some(n) if n > 0 => {
            futures::stream::iter(futs)
                .buffered(n)
                .collect::<Vec<_>>()
                .await
        }
        _ => futures::future::join_all(futs).await,
    }
}

/// Event emitted during chain loop execution for observability.
#[derive(Debug, Clone)]
pub enum ChainEvent {
    /// Emitted before the provider is called for an iteration.
    IterationStart {
        /// 1-based iteration number.
        iteration: usize,
        /// The chain limit.
        limit: usize,
        /// Current message history being sent to the provider.
        messages: Vec<Message>,
    },
    /// Emitted after an iteration completes (chunks collected, tool calls extracted).
    IterationEnd {
        /// 1-based iteration number.
        iteration: usize,
        /// Per-iteration token usage, if the provider reported it.
        usage: Option<Usage>,
        /// Cumulative usage across all iterations up to and including this one.
        cumulative_usage: Option<Usage>,
        /// Tool calls extracted from this iteration's response.
        tool_calls: Vec<ToolCall>,
    },
    /// Emitted when the budget is exhausted (after completing the current iteration).
    BudgetExhausted {
        /// Cumulative usage at the point the budget was exceeded.
        cumulative_usage: Usage,
        /// The budget limit that was exceeded.
        budget: u64,
    },
}

/// Why a chain with a schema stopped without an answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingAnswer {
    /// The chain limit or the budget was reached during a tool turn.
    StillCallingTools,
    /// The token limit cut off the last reply.
    CutOff,
    /// The last reply had no text.
    Empty,
    /// The last reply was not a single JSON document.
    NotJson,
}

/// Result of a chain loop execution.
#[derive(Debug)]
pub struct ChainResult {
    /// All chunks from all iterations.
    pub chunks: Vec<Chunk>,
    /// All tool results from all iterations (in execution order).
    pub tool_results: Vec<ToolResult>,
    /// Accumulated usage across all iterations.
    pub total_usage: Option<Usage>,
    /// Whether the chain stopped because the budget was exhausted.
    pub budget_exhausted: bool,
    /// Final message history after the chain loop completes — includes the
    /// seed messages, every assistant turn, and any tool-result messages.
    pub messages: Vec<Message>,
    /// Why the final iteration stopped, if the provider reported it.
    pub stop_reason: Option<StopReason>,
    /// Set if the prompt had a schema but the chain stopped without an answer.
    /// See [`ChainResult::ensure_answer`].
    pub missing_answer: Option<MissingAnswer>,
    /// How many of `messages` came from the prompt.
    history_len: usize,
}

impl ChainResult {
    /// The text to log for this chain. This is the output, or the last reply if
    /// it was left out of the output because it is not an answer.
    pub fn reply_text(&self) -> String {
        let new_messages = &self.messages[self.history_len..];
        let last_reply = new_messages.iter().rfind(|m| m.role == Role::Assistant);
        match last_reply {
            Some(reply) if self.missing_answer.is_some() => reply.content.clone(),
            _ => collect_text(&self.chunks),
        }
    }

    /// Fail if the prompt had a schema and the chain stopped before the model
    /// gave its answer. Callers with tools and a schema should check this
    /// before using the text.
    pub fn ensure_answer(&self) -> crate::Result<()> {
        let cause = match self.missing_answer {
            None => return Ok(()),
            Some(MissingAnswer::StillCallingTools) => {
                "the chain limit or budget was reached while the model was still calling tools"
            }
            Some(MissingAnswer::CutOff) => {
                "the reply was cut off by the token limit (raise max_tokens)"
            }
            Some(MissingAnswer::Empty) => "the model returned an empty reply",
            Some(MissingAnswer::NotJson) => "the reply is not valid JSON",
        };
        Err(LlmError::Config(format!(
            "no answer matching the schema: {cause}"
        )))
    }
}

/// Why a chain failed, and what it had done by then.
#[derive(Debug)]
pub struct ChainError {
    pub source: LlmError,
    /// The completed iterations, if any of them ran tools.
    pub completed: Option<Box<ChainResult>>,
}

impl ChainError {
    /// Split the outcome of a chain into the work to log and the error to
    /// return after that, because tools may have run before the failure. A
    /// missing answer counts as an error. See [`ChainResult::ensure_answer`].
    ///
    /// Returns the error directly if there is nothing to log.
    pub fn split(
        outcome: Result<ChainResult, ChainError>,
    ) -> crate::Result<(ChainResult, Option<LlmError>)> {
        match outcome {
            Ok(result) => {
                let failure = result.ensure_answer().err();
                Ok((result, failure))
            }
            Err(ChainError { source, completed: Some(result) }) => Ok((*result, Some(source))),
            Err(ChainError { source, completed: None }) => Err(source),
        }
    }
}

impl std::fmt::Display for ChainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.source.fmt(f)
    }
}

impl std::error::Error for ChainError {}

impl From<ChainError> for LlmError {
    fn from(error: ChainError) -> Self {
        error.source
    }
}

/// Run a chain loop: execute -> collect tool calls -> execute tools -> repeat.
///
/// Stops when:
/// - No tool calls are returned (normal completion)
/// - the reply was cut off or refused (its tool calls are dropped, not run)
/// - `chain_limit` iterations are reached
/// - `budget` is exceeded (graceful stop after completing current iteration)
///
/// Fails without running any tool of a reply if one of its tool calls has
/// arguments that are not valid JSON. If a later iteration fails, the error
/// holds the completed ones. Callers that log should use [`ChainError::split`].
///
/// `on_chunk` is called for every chunk from every iteration. The exception is
/// a prompt with both a schema and tools: its text must be a single JSON
/// document, so text that comes with tool calls and an answer that is not
/// complete JSON are left out of the output, and each iteration's chunks are
/// passed on once it completes. The message history keeps all text.
///
/// The chain accumulates a `Vec<Message>` across iterations so that each
/// provider call sees the full conversation history (user, assistant+tools,
/// tool results, ...).
#[allow(clippy::too_many_arguments)]
pub async fn chain(
    provider: &dyn Provider,
    model: &str,
    initial_prompt: Prompt,
    key: Option<&str>,
    stream: bool,
    executor: &dyn ToolExecutor,
    chain_limit: usize,
    on_chunk: &mut dyn FnMut(&Chunk),
    on_event: Option<&mut dyn FnMut(&ChainEvent)>,
    budget: Option<u64>,
    parallel: ParallelConfig,
) -> Result<ChainResult, ChainError> {
    let messages = if initial_prompt.messages.is_empty() {
        vec![Message::user(&initial_prompt.text)]
    } else {
        initial_prompt.messages.clone()
    };
    let mut result = ChainResult {
        chunks: Vec::new(),
        tool_results: Vec::new(),
        total_usage: None,
        budget_exhausted: false,
        history_len: messages.len(),
        messages,
        stop_reason: None,
        // Stays set if the loop ends on a tool turn.
        missing_answer: initial_prompt
            .schema
            .is_some()
            .then_some(MissingAnswer::StillCallingTools),
    };
    let outcome = run_iterations(
        &mut result, provider, model, &initial_prompt, key, stream, executor, chain_limit,
        on_chunk, on_event, budget, parallel,
    )
    .await;
    match outcome {
        Ok(()) => Ok(result),
        Err(source) => {
            let ran_tools = !result.tool_results.is_empty();
            let completed = ran_tools.then(|| Box::new(result));
            Err(ChainError { source, completed })
        }
    }
}

/// The loop of [`chain`]. `result` holds the state, and changes only once an
/// iteration is complete.
#[allow(clippy::too_many_arguments)]
async fn run_iterations(
    result: &mut ChainResult,
    provider: &dyn Provider,
    model: &str,
    initial_prompt: &Prompt,
    key: Option<&str>,
    stream: bool,
    executor: &dyn ToolExecutor,
    chain_limit: usize,
    on_chunk: &mut dyn FnMut(&Chunk),
    mut on_event: Option<&mut dyn FnMut(&ChainEvent)>,
    budget: Option<u64>,
    parallel: ParallelConfig,
) -> crate::Result<()> {
    // With a schema the output must be one JSON document, so remarks the model
    // makes before a tool call are kept out of it.
    let final_text_only = initial_prompt.schema.is_some() && !initial_prompt.tools.is_empty();

    for iteration in 1..=chain_limit {
        if let Some(cb) = &mut on_event {
            cb(&ChainEvent::IterationStart {
                iteration,
                limit: chain_limit,
                messages: result.messages.clone(),
            });
        }

        // Build prompt with accumulated messages + preserved metadata
        let mut prompt = Prompt::new(&initial_prompt.text)
            .with_tools(initial_prompt.tools.clone())
            .with_messages(result.messages.clone())
            .with_attachments(initial_prompt.attachments.clone());
        prompt.options = initial_prompt.options.clone();
        if let Some(system) = &initial_prompt.system {
            prompt = prompt.with_system(system);
        }
        if let Some(schema) = &initial_prompt.schema {
            prompt = prompt.with_schema(schema.clone());
        }

        let response_stream = provider.execute(model, &prompt, key, stream).await?;

        let mut iteration_chunks = Vec::new();
        let mut pinned = std::pin::pin!(response_stream);

        while let Some(chunk) = pinned.next().await {
            let chunk = chunk?;
            if !final_text_only {
                on_chunk(&chunk);
            }
            iteration_chunks.push(chunk);
        }

        let stop_reason = collect_stop_reason(&iteration_chunks);
        let text = collect_text(&iteration_chunks);
        // What keeps the text from being an answer, if this is the final turn of
        // a schema prompt. The text before a cut-off call is a remark. Text
        // without a call can hit the limit right after its closing brace, so it
        // only counts as cut off if it is not complete JSON. A refusal is the
        // model's final word, even without any text.
        let started_call =
            iteration_chunks.iter().any(|c| matches!(c, Chunk::ToolCallStart { .. }));
        let is_json = serde_json::from_str::<serde_json::Value>(&text).is_ok();
        let answer_problem = match stop_reason {
            Some(StopReason::Refusal) => None,
            Some(StopReason::MaxTokens) if started_call || !is_json => Some(MissingAnswer::CutOff),
            _ if is_json => None,
            _ if text.trim().is_empty() => Some(MissingAnswer::Empty),
            _ => Some(MissingAnswer::NotJson),
        };
        // A reply that was cut off or refused may hold partial tool calls. They
        // must not run, and keeping them without results would make the history
        // invalid for the next request.
        if matches!(
            stop_reason,
            Some(StopReason::MaxTokens | StopReason::Refusal)
        ) {
            iteration_chunks.retain(|c| {
                !matches!(c, Chunk::ToolCallStart { .. } | Chunk::ToolCallDelta { .. })
            });
        }

        // One malformed call fails the whole reply, before any tool runs.
        let tool_calls = try_collect_tool_calls(&iteration_chunks)?;
        let usage = collect_usage(&iteration_chunks);

        result.stop_reason = stop_reason;
        // Accumulate usage
        result.total_usage = match (&result.total_usage, &usage) {
            (Some(cum), Some(iter_usage)) => Some(cum.add(iter_usage)),
            (None, Some(iter_usage)) => Some(iter_usage.clone()),
            (cum, None) => cum.clone(),
        };

        // Whether the text is the answer is only known once the reply is
        // complete.
        if final_text_only {
            if !tool_calls.is_empty() || answer_problem.is_some() {
                iteration_chunks.retain(|c| !matches!(c, Chunk::Text(_)));
            }
            iteration_chunks.iter().for_each(&mut *on_chunk);
        }

        if let Some(cb) = &mut on_event {
            cb(&ChainEvent::IterationEnd {
                iteration,
                usage: usage.clone(),
                cumulative_usage: result.total_usage.clone(),
                tool_calls: tool_calls.clone(),
            });
        }

        result.chunks.extend(iteration_chunks);

        // Append assistant message to history
        result.messages.push(Message::assistant_with_tool_calls(&text, tool_calls.clone()));

        if tool_calls.is_empty() {
            result.missing_answer = result.missing_answer.and(answer_problem);
            break;
        }

        // Check budget after completing the iteration
        if let (Some(b), Some(cum)) = (budget, &result.total_usage)
            && cum.total() >= b
        {
            result.budget_exhausted = true;
            if let Some(cb) = &mut on_event {
                cb(&ChainEvent::BudgetExhausted {
                    cumulative_usage: cum.clone(),
                    budget: b,
                });
            }
            break;
        }

        // Execute tool calls (parallel by default, order-preserving).
        let tool_results = dispatch_tools(executor, &initial_prompt.tools, &tool_calls, &parallel).await;

        result.tool_results.extend(tool_results.clone());

        // Append tool results to history
        result.messages.push(Message::tool_results(tool_results));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::ResponseStream;
    use crate::types::ModelInfo;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    // Mock provider that returns pre-configured responses and captures prompts
    struct MockProvider {
        responses: Vec<Vec<Chunk>>,
        call_count: AtomicUsize,
        captured_prompts: Arc<Mutex<Vec<Prompt>>>,
    }

    impl MockProvider {
        fn new(responses: Vec<Vec<Chunk>>) -> Self {
            Self {
                responses,
                call_count: AtomicUsize::new(0),
                captured_prompts: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), async_trait)]
    #[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
    impl Provider for MockProvider {
        fn id(&self) -> &str {
            "mock"
        }
        fn models(&self) -> Vec<ModelInfo> {
            vec![ModelInfo::new("mock-model")]
        }
        async fn execute(
            &self,
            _model: &str,
            prompt: &Prompt,
            _key: Option<&str>,
            _stream: bool,
        ) -> crate::Result<ResponseStream> {
            self.captured_prompts.lock().unwrap().push(prompt.clone());
            let idx = self.call_count.fetch_add(1, Ordering::SeqCst);
            let chunks = if idx < self.responses.len() {
                self.responses[idx].clone()
            } else {
                // Fallback: return last response
                self.responses.last().cloned().unwrap_or_default()
            };
            let items: Vec<Result<Chunk, LlmError>> = chunks.into_iter().map(Ok).collect();
            Ok(Box::pin(futures::stream::iter(items)))
        }
    }

    // Mock executor
    struct MockExecutor;

    #[cfg_attr(not(target_arch = "wasm32"), async_trait)]
    #[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
    impl ToolExecutor for MockExecutor {
        async fn execute(&self, call: &ToolCall) -> ToolResult {
            ToolResult {
                name: call.name.clone(),
                output: format!("result for {}", call.name),
                tool_call_id: call.tool_call_id.clone(),
                error: None,
            }
        }
    }

    struct ErrorExecutor;

    #[cfg_attr(not(target_arch = "wasm32"), async_trait)]
    #[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
    impl ToolExecutor for ErrorExecutor {
        async fn execute(&self, call: &ToolCall) -> ToolResult {
            ToolResult {
                name: call.name.clone(),
                output: String::new(),
                tool_call_id: call.tool_call_id.clone(),
                error: Some("tool failed".into()),
            }
        }
    }

    fn text_response(text: &str) -> Vec<Chunk> {
        vec![Chunk::Text(text.into()), Chunk::Done]
    }

    fn tool_call_response(name: &str, id: &str, args: &str) -> Vec<Chunk> {
        vec![
            Chunk::ToolCallStart {
                name: name.into(),
                id: Some(id.into()),
            },
            Chunk::ToolCallDelta {
                content: args.into(),
            },
            Chunk::Done,
        ]
    }

    fn make_tool() -> Tool {
        Tool {
            name: "test_tool".into(),
            description: "A test".into(),
            input_schema: serde_json::json!({"type": "object"}),
        }
    }

    #[tokio::test]
    async fn chain_no_tool_calls_single_iteration() {
        let provider = MockProvider::new(vec![text_response("Hello!")]);
        let prompt = Prompt::new("Hi").with_tools(vec![make_tool()]);
        let mut callback_count = 0;

        let result = chain(
            &provider,
            "mock-model",
            prompt,
            None,
            false,
            &MockExecutor,
            5,
            &mut |_| callback_count += 1,
            None,
            None,
            ParallelConfig::default(),
        )
        .await
        .unwrap();

        assert_eq!(crate::collect_text(&result.chunks), "Hello!");
        assert!(result.tool_results.is_empty());
        assert_eq!(callback_count, 2); // Text + Done
        assert_eq!(provider.call_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn chain_single_tool_call_two_iterations() {
        let provider = MockProvider::new(vec![
            tool_call_response("test_tool", "tc_1", "{}"),
            text_response("Done!"),
        ]);
        let prompt = Prompt::new("Do something").with_tools(vec![make_tool()]);

        let result = chain(
            &provider,
            "mock-model",
            prompt,
            None,
            false,
            &MockExecutor,
            5,
            &mut |_| {},
            None,
            None,
            ParallelConfig::default(),
        )
        .await
        .unwrap();

        assert_eq!(crate::collect_text(&result.chunks), "Done!");
        assert_eq!(result.tool_results.len(), 1);
        assert_eq!(result.tool_results[0].name, "test_tool");
        assert_eq!(provider.call_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn chain_limit_stops_loop() {
        // Always returns tool calls - should stop at limit
        let provider = MockProvider::new(vec![
            tool_call_response("test_tool", "tc_1", "{}"),
        ]);
        let prompt = Prompt::new("Loop").with_tools(vec![make_tool()]);

        let result = chain(
            &provider,
            "mock-model",
            prompt,
            None,
            false,
            &MockExecutor,
            3,
            &mut |_| {},
            None,
            None,
            ParallelConfig::default(),
        )
        .await
        .unwrap();

        assert_eq!(provider.call_count.load(Ordering::SeqCst), 3);
        assert_eq!(result.tool_results.len(), 3);
    }

    #[tokio::test]
    async fn chain_multiple_tool_calls() {
        let response = vec![
            Chunk::ToolCallStart {
                name: "tool_a".into(),
                id: Some("tc_1".into()),
            },
            Chunk::ToolCallDelta {
                content: "{}".into(),
            },
            Chunk::ToolCallStart {
                name: "tool_b".into(),
                id: Some("tc_2".into()),
            },
            Chunk::ToolCallDelta {
                content: "{}".into(),
            },
            Chunk::Done,
        ];

        let provider = MockProvider::new(vec![response, text_response("All done")]);
        let prompt = Prompt::new("Do both").with_tools(vec![make_tool()]);

        let result = chain(
            &provider,
            "mock-model",
            prompt,
            None,
            false,
            &MockExecutor,
            5,
            &mut |_| {},
            None,
            None,
            ParallelConfig::default(),
        )
        .await
        .unwrap();

        assert_eq!(crate::collect_text(&result.chunks), "All done");
        assert_eq!(result.tool_results.len(), 2);
        assert_eq!(result.tool_results[0].name, "tool_a");
        assert_eq!(result.tool_results[1].name, "tool_b");
        assert_eq!(provider.call_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn chain_tool_error_continues() {
        let provider = MockProvider::new(vec![
            tool_call_response("test_tool", "tc_1", "{}"),
            text_response("Handled error"),
        ]);
        let prompt = Prompt::new("Try").with_tools(vec![make_tool()]);

        let result = chain(
            &provider,
            "mock-model",
            prompt,
            None,
            false,
            &ErrorExecutor,
            5,
            &mut |_| {},
            None,
            None,
            ParallelConfig::default(),
        )
        .await
        .unwrap();

        assert_eq!(crate::collect_text(&result.chunks), "Handled error");
        assert_eq!(result.tool_results.len(), 1);
        assert!(result.tool_results[0].error.is_some());
        assert_eq!(provider.call_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn chain_callback_receives_chunks() {
        let provider = MockProvider::new(vec![text_response("Hi")]);
        let prompt = Prompt::new("Hello").with_tools(vec![make_tool()]);
        let received = Arc::new(std::sync::Mutex::new(Vec::new()));
        let received_clone = received.clone();

        let _ = chain(
            &provider,
            "mock-model",
            prompt,
            None,
            false,
            &MockExecutor,
            5,
            &mut |chunk| received_clone.lock().unwrap().push(chunk.clone()),
            None,
            None,
            ParallelConfig::default(),
        )
        .await
        .unwrap();

        let chunks = received.lock().unwrap();
        assert_eq!(chunks.len(), 2);
        assert!(matches!(&chunks[0], Chunk::Text(t) if t == "Hi"));
        assert!(matches!(&chunks[1], Chunk::Done));
    }

    #[tokio::test]
    async fn chain_accumulates_messages_across_turns() {
        // 3-iteration test: tool call → tool call → text
        let provider = MockProvider::new(vec![
            tool_call_response("test_tool", "tc_1", "{}"),
            tool_call_response("test_tool", "tc_2", "{}"),
            text_response("Done!"),
        ]);
        let prompt = Prompt::new("Do it").with_tools(vec![make_tool()]);

        let _ = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        let prompts = provider.captured_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 3);

        // Iteration 1: [user]
        assert_eq!(prompts[0].messages.len(), 1);
        assert_eq!(prompts[0].messages[0].role, crate::Role::User);

        // Iteration 2: [user, assistant+tools, tool_results]
        assert_eq!(prompts[1].messages.len(), 3);
        assert_eq!(prompts[1].messages[0].role, crate::Role::User);
        assert_eq!(prompts[1].messages[1].role, crate::Role::Assistant);
        assert!(!prompts[1].messages[1].tool_calls.is_empty());
        assert_eq!(prompts[1].messages[2].role, crate::Role::Tool);

        // Iteration 3: [user, assistant+tools, tool_results, assistant+tools, tool_results]
        assert_eq!(prompts[2].messages.len(), 5);
    }

    #[tokio::test]
    async fn chain_preserves_initial_messages() {
        let initial = vec![
            Message::user("Earlier question"),
            Message::assistant("Earlier answer"),
        ];
        let provider = MockProvider::new(vec![text_response("Follow up done")]);
        let prompt = Prompt::new("Follow up")
            .with_tools(vec![make_tool()])
            .with_messages(initial);

        let _ = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        let prompts = provider.captured_prompts.lock().unwrap();
        // Should see initial 2 messages preserved
        assert_eq!(prompts[0].messages.len(), 2);
        assert_eq!(prompts[0].messages[0].content, "Earlier question");
        assert_eq!(prompts[0].messages[1].content, "Earlier answer");
    }

    #[tokio::test]
    async fn chain_captures_assistant_text_in_history() {
        // Provider returns text + tool call in first response
        let response1 = vec![
            Chunk::Text("Let me check. ".into()),
            Chunk::ToolCallStart { name: "test_tool".into(), id: Some("tc_1".into()) },
            Chunk::ToolCallDelta { content: "{}".into() },
            Chunk::Done,
        ];
        let provider = MockProvider::new(vec![response1, text_response("All done")]);
        let prompt = Prompt::new("Do it").with_tools(vec![make_tool()]);

        let _ = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        let prompts = provider.captured_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 2);
        // Second prompt should have assistant message with both text and tool_calls
        let assistant = &prompts[1].messages[1];
        assert_eq!(assistant.role, crate::Role::Assistant);
        assert_eq!(assistant.content, "Let me check. ");
        assert_eq!(assistant.tool_calls.len(), 1);
        assert_eq!(assistant.tool_calls[0].name, "test_tool");
    }

    #[tokio::test]
    async fn chain_emits_iteration_start_event() {
        let provider = MockProvider::new(vec![text_response("Hello!")]);
        let prompt = Prompt::new("Hi").with_tools(vec![make_tool()]);
        let mut events = Vec::new();

        let _ = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {},
            Some(&mut |e: &ChainEvent| events.push(e.clone())),
            None,
            ParallelConfig::default(),
        ).await.unwrap();

        assert_eq!(events.len(), 2); // IterationStart + IterationEnd
        match &events[0] {
            ChainEvent::IterationStart { iteration, limit, messages } => {
                assert_eq!(*iteration, 1);
                assert_eq!(*limit, 5);
                assert_eq!(messages.len(), 1);
                assert_eq!(messages[0].role, crate::Role::User);
            }
            _ => panic!("expected IterationStart"),
        }
        match &events[1] {
            ChainEvent::IterationEnd { iteration, usage, cumulative_usage, tool_calls } => {
                assert_eq!(*iteration, 1);
                assert!(usage.is_none());
                assert!(cumulative_usage.is_none());
                assert!(tool_calls.is_empty());
            }
            _ => panic!("expected IterationEnd"),
        }
    }

    #[tokio::test]
    async fn chain_emits_per_iteration_usage() {
        let response1 = vec![
            Chunk::ToolCallStart { name: "test_tool".into(), id: Some("tc_1".into()) },
            Chunk::ToolCallDelta { content: "{}".into() },
            Chunk::Usage(Usage { input: Some(10), output: Some(5), details: None }),
            Chunk::Done,
        ];
        let response2 = vec![
            Chunk::Text("Done".into()),
            Chunk::Usage(Usage { input: Some(20), output: Some(10), details: None }),
            Chunk::Done,
        ];
        let provider = MockProvider::new(vec![response1, response2]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);
        let mut events = Vec::new();

        let _ = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {},
            Some(&mut |e: &ChainEvent| events.push(e.clone())),
            None,
            ParallelConfig::default(),
        ).await.unwrap();

        // 2 iterations -> 4 events (start, end, start, end)
        assert_eq!(events.len(), 4);
        match &events[1] {
            ChainEvent::IterationEnd { iteration, usage, cumulative_usage, tool_calls } => {
                assert_eq!(*iteration, 1);
                let u = usage.as_ref().unwrap();
                assert_eq!(u.input, Some(10));
                assert_eq!(u.output, Some(5));
                let cum = cumulative_usage.as_ref().unwrap();
                assert_eq!(cum.input, Some(10));
                assert_eq!(cum.output, Some(5));
                assert_eq!(tool_calls.len(), 1);
            }
            _ => panic!("expected IterationEnd"),
        }
        match &events[3] {
            ChainEvent::IterationEnd { iteration, usage, cumulative_usage, tool_calls } => {
                assert_eq!(*iteration, 2);
                let u = usage.as_ref().unwrap();
                assert_eq!(u.input, Some(20));
                assert_eq!(u.output, Some(10));
                let cum = cumulative_usage.as_ref().unwrap();
                assert_eq!(cum.input, Some(30));
                assert_eq!(cum.output, Some(15));
                assert!(tool_calls.is_empty());
            }
            _ => panic!("expected IterationEnd"),
        }
    }

    #[tokio::test]
    async fn chain_events_correct_sequence() {
        // 3-iteration chain: tool -> tool -> text
        let provider = MockProvider::new(vec![
            tool_call_response("test_tool", "tc_1", "{}"),
            tool_call_response("test_tool", "tc_2", "{}"),
            text_response("Done!"),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);
        let mut events = Vec::new();

        let _ = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {},
            Some(&mut |e: &ChainEvent| events.push(e.clone())),
            None,
            ParallelConfig::default(),
        ).await.unwrap();

        assert_eq!(events.len(), 6);
        assert!(matches!(&events[0], ChainEvent::IterationStart { iteration: 1, .. }));
        assert!(matches!(&events[1], ChainEvent::IterationEnd { iteration: 1, .. }));
        assert!(matches!(&events[2], ChainEvent::IterationStart { iteration: 2, .. }));
        assert!(matches!(&events[3], ChainEvent::IterationEnd { iteration: 2, .. }));
        assert!(matches!(&events[4], ChainEvent::IterationStart { iteration: 3, .. }));
        assert!(matches!(&events[5], ChainEvent::IterationEnd { iteration: 3, .. }));

        // Verify tool calls in end events
        if let ChainEvent::IterationEnd { tool_calls, cumulative_usage, .. } = &events[1] {
            assert_eq!(tool_calls.len(), 1);
            assert!(cumulative_usage.is_none()); // no usage in mock tool_call_response
        }
        if let ChainEvent::IterationEnd { tool_calls, .. } = &events[5] {
            assert!(tool_calls.is_empty());
        }

        // Verify message growth in start events
        if let ChainEvent::IterationStart { messages, .. } = &events[0] {
            assert_eq!(messages.len(), 1); // [user]
        }
        if let ChainEvent::IterationStart { messages, .. } = &events[2] {
            assert_eq!(messages.len(), 3); // [user, assistant+tools, tool]
        }
        if let ChainEvent::IterationStart { messages, .. } = &events[4] {
            assert_eq!(messages.len(), 5); // [user, a+t, tool, a+t, tool]
        }
    }

    #[tokio::test]
    async fn chain_none_on_event_works() {
        let provider = MockProvider::new(vec![
            tool_call_response("test_tool", "tc_1", "{}"),
            text_response("Done!"),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        assert_eq!(crate::collect_text(&result.chunks), "Done!");
        assert_eq!(result.tool_results.len(), 1);
    }

    // --- ChainResult.total_usage tests ---

    fn text_response_with_usage(text: &str, input: u64, output: u64) -> Vec<Chunk> {
        vec![
            Chunk::Text(text.into()),
            Chunk::Usage(Usage { input: Some(input), output: Some(output), details: None }),
            Chunk::Done,
        ]
    }

    fn tool_call_response_with_usage(name: &str, id: &str, args: &str, input: u64, output: u64) -> Vec<Chunk> {
        vec![
            Chunk::ToolCallStart { name: name.into(), id: Some(id.into()) },
            Chunk::ToolCallDelta { content: args.into() },
            Chunk::Usage(Usage { input: Some(input), output: Some(output), details: None }),
            Chunk::Done,
        ]
    }

    #[tokio::test]
    async fn chain_result_total_usage_single_iteration() {
        let provider = MockProvider::new(vec![
            text_response_with_usage("Hello!", 10, 5),
        ]);
        let prompt = Prompt::new("Hi").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        let usage = result.total_usage.unwrap();
        assert_eq!(usage.input, Some(10));
        assert_eq!(usage.output, Some(5));
        assert!(!result.budget_exhausted);
    }

    #[tokio::test]
    async fn chain_result_total_usage_multi_iteration() {
        let provider = MockProvider::new(vec![
            tool_call_response_with_usage("test_tool", "tc_1", "{}", 10, 5),
            text_response_with_usage("Done!", 20, 10),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        let usage = result.total_usage.unwrap();
        assert_eq!(usage.input, Some(30));
        assert_eq!(usage.output, Some(15));
    }

    #[tokio::test]
    async fn chain_result_total_usage_none() {
        let provider = MockProvider::new(vec![text_response("Hello!")]);
        let prompt = Prompt::new("Hi").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        assert!(result.total_usage.is_none());
    }

    // --- cumulative_usage in ChainEvent::IterationEnd ---

    #[tokio::test]
    async fn chain_event_cumulative_usage() {
        let provider = MockProvider::new(vec![
            tool_call_response_with_usage("test_tool", "tc_1", "{}", 10, 5),
            text_response_with_usage("Done!", 20, 10),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);
        let mut events = Vec::new();

        let _ = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {},
            Some(&mut |e: &ChainEvent| events.push(e.clone())),
            None,
            ParallelConfig::default(),
        ).await.unwrap();

        // 2 iterations -> 4 events
        assert_eq!(events.len(), 4);

        // Iter 1 end: cumulative = (10, 5)
        if let ChainEvent::IterationEnd { cumulative_usage, .. } = &events[1] {
            let cum = cumulative_usage.as_ref().unwrap();
            assert_eq!(cum.input, Some(10));
            assert_eq!(cum.output, Some(5));
        } else {
            panic!("expected IterationEnd");
        }

        // Iter 2 end: cumulative = (30, 15)
        if let ChainEvent::IterationEnd { cumulative_usage, .. } = &events[3] {
            let cum = cumulative_usage.as_ref().unwrap();
            assert_eq!(cum.input, Some(30));
            assert_eq!(cum.output, Some(15));
        } else {
            panic!("expected IterationEnd");
        }
    }

    // --- Budget enforcement tests ---

    #[tokio::test]
    async fn chain_budget_stops_when_exceeded() {
        // budget=25, iter1 usage=30 (10+20) → stops after 1 iteration
        let provider = MockProvider::new(vec![
            tool_call_response_with_usage("test_tool", "tc_1", "{}", 10, 20),
            text_response_with_usage("Should not reach", 10, 10),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, Some(25),
            ParallelConfig::default(),
        ).await.unwrap();

        assert!(result.budget_exhausted);
        assert_eq!(provider.call_count.load(Ordering::SeqCst), 1);
        let usage = result.total_usage.unwrap();
        assert_eq!(usage.total(), 30);
    }

    #[tokio::test]
    async fn chain_budget_allows_under() {
        // budget=100, iter1 usage=15 → text response, continues normally
        let provider = MockProvider::new(vec![
            text_response_with_usage("Hello!", 10, 5),
        ]);
        let prompt = Prompt::new("Hi").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, Some(100),
            ParallelConfig::default(),
        ).await.unwrap();

        assert!(!result.budget_exhausted);
        assert_eq!(provider.call_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn chain_budget_multi_iteration_accumulates() {
        // budget=40, iter1=15, iter2=15, iter3 would exceed → stops after 2
        let provider = MockProvider::new(vec![
            tool_call_response_with_usage("test_tool", "tc_1", "{}", 10, 5),
            tool_call_response_with_usage("test_tool", "tc_2", "{}", 10, 5),
            text_response_with_usage("Should not reach", 10, 5),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, Some(40),
            ParallelConfig::default(),
        ).await.unwrap();

        // iter1: 15 total (under 40), iter2: 30 total (under 40) → both allowed
        // Actually 30 < 40, so it should continue. Let me set budget to 25 instead.
        assert!(!result.budget_exhausted);
        // With budget=40 and 15 per iter, it will do 2 tool iterations (30 total < 40)
        // then the 3rd would run (15+15+15=45 > 40 would trigger IF there were tool calls)
        // But actually iter 3 is text, so it stops naturally
        assert_eq!(provider.call_count.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn chain_budget_multi_iteration_stops() {
        // budget=25, iter1=15 (ok), iter2=15 (cumulative=30 > 25) → stops
        let provider = MockProvider::new(vec![
            tool_call_response_with_usage("test_tool", "tc_1", "{}", 10, 5),
            tool_call_response_with_usage("test_tool", "tc_2", "{}", 10, 5),
            text_response_with_usage("Should not reach", 10, 5),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, Some(25),
            ParallelConfig::default(),
        ).await.unwrap();

        assert!(result.budget_exhausted);
        assert_eq!(provider.call_count.load(Ordering::SeqCst), 2);
        let usage = result.total_usage.unwrap();
        assert_eq!(usage.total(), 30);
    }

    #[tokio::test]
    async fn chain_budget_none_no_enforcement() {
        let provider = MockProvider::new(vec![
            tool_call_response_with_usage("test_tool", "tc_1", "{}", 100, 100),
            text_response_with_usage("Done!", 100, 100),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        assert!(!result.budget_exhausted);
        assert_eq!(provider.call_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn chain_budget_emits_event() {
        let provider = MockProvider::new(vec![
            tool_call_response_with_usage("test_tool", "tc_1", "{}", 20, 15),
            text_response_with_usage("Should not reach", 10, 10),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);
        let mut events = Vec::new();

        let _ = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {},
            Some(&mut |e: &ChainEvent| events.push(e.clone())),
            Some(30),
            ParallelConfig::default(),
        ).await.unwrap();

        // Should have: IterationStart, IterationEnd, BudgetExhausted
        assert_eq!(events.len(), 3);
        match &events[2] {
            ChainEvent::BudgetExhausted { cumulative_usage, budget } => {
                assert_eq!(*budget, 30);
                assert_eq!(cumulative_usage.total(), 35);
            }
            _ => panic!("expected BudgetExhausted, got {:?}", events[2]),
        }
    }

    // --- Parallel tool dispatch tests ---

    /// Executor whose call latency is inversely proportional to the call's
    /// position in the input slice: the last call finishes first. If dispatch
    /// is sequential, the wall-clock is ~sum(delays); if parallel, ~max(delays).
    /// Order of `tool_results` must still match input order.
    struct StaggeredExecutor {
        total: usize,
        per_call_ms: u64,
    }

    #[cfg_attr(not(target_arch = "wasm32"), async_trait)]
    #[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
    impl ToolExecutor for StaggeredExecutor {
        async fn execute(&self, call: &ToolCall) -> ToolResult {
            // Extract the input index from the tool_call_id (e.g. "tc_3" -> 3).
            let idx: usize = call
                .tool_call_id
                .as_deref()
                .and_then(|s| s.strip_prefix("tc_"))
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            // Later calls sleep shorter so they finish first.
            let sleep_ms = self.per_call_ms * (self.total as u64 - idx as u64);
            tokio::time::sleep(std::time::Duration::from_millis(sleep_ms)).await;
            ToolResult {
                name: call.name.clone(),
                output: format!("result for {}", call.tool_call_id.as_deref().unwrap_or("?")),
                tool_call_id: call.tool_call_id.clone(),
                error: None,
            }
        }
    }

    /// Build a provider response that emits N tool calls in a single turn,
    /// followed by a text response for the next iteration.
    fn multi_tool_call_response(n: usize) -> Vec<Chunk> {
        let mut chunks = Vec::new();
        for i in 0..n {
            chunks.push(Chunk::ToolCallStart {
                name: "test_tool".into(),
                id: Some(format!("tc_{i}")),
            });
            chunks.push(Chunk::ToolCallDelta {
                content: "{}".into(),
            });
        }
        chunks.push(Chunk::Done);
        chunks
    }

    #[tokio::test]
    async fn chain_parallel_preserves_tool_call_order() {
        const N: usize = 5;
        const PER_CALL_MS: u64 = 100;

        let provider = MockProvider::new(vec![
            multi_tool_call_response(N),
            text_response("Done!"),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);
        let executor = StaggeredExecutor {
            total: N,
            per_call_ms: PER_CALL_MS,
        };

        let start = std::time::Instant::now();
        let result = chain(
            &provider,
            "mock-model",
            prompt,
            None,
            false,
            &executor,
            5,
            &mut |_| {},
            None,
            None,
            ParallelConfig {
                enabled: true,
                max_concurrent: None,
            },
        )
        .await
        .unwrap();
        let elapsed = start.elapsed();

        assert_eq!(result.tool_results.len(), N);
        for i in 0..N {
            assert_eq!(
                result.tool_results[i].tool_call_id.as_deref(),
                Some(format!("tc_{i}").as_str()),
                "result {i} out of order"
            );
        }

        // Sequential total would be PER_CALL_MS * (N + N-1 + ... + 1) = 1500ms.
        // Parallel total should be dominated by the longest call (~500ms).
        // Give a generous ceiling to avoid flakiness.
        let sequential_sum_ms = PER_CALL_MS * (1..=N as u64).sum::<u64>();
        assert!(
            elapsed.as_millis() < (sequential_sum_ms as u128) / 2,
            "parallel dispatch took {elapsed:?}, expected << {sequential_sum_ms}ms"
        );
    }

    /// Executor that tracks the maximum number of concurrent `execute()`
    /// calls in flight. Used to verify that `max_concurrent` caps actual
    /// parallelism.
    struct ConcurrencyProbe {
        live: Arc<AtomicUsize>,
        peak: Arc<AtomicUsize>,
        sleep_ms: u64,
    }

    #[cfg_attr(not(target_arch = "wasm32"), async_trait)]
    #[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
    impl ToolExecutor for ConcurrencyProbe {
        async fn execute(&self, call: &ToolCall) -> ToolResult {
            let live_now = self.live.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(live_now, Ordering::SeqCst);
            tokio::time::sleep(std::time::Duration::from_millis(self.sleep_ms)).await;
            self.live.fetch_sub(1, Ordering::SeqCst);
            ToolResult {
                name: call.name.clone(),
                output: "ok".into(),
                tool_call_id: call.tool_call_id.clone(),
                error: None,
            }
        }
    }

    #[tokio::test]
    async fn chain_parallel_bounded_concurrency() {
        const N: usize = 5;
        const CAP: usize = 2;

        let provider = MockProvider::new(vec![
            multi_tool_call_response(N),
            text_response("Done!"),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);
        let live = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let executor = ConcurrencyProbe {
            live: live.clone(),
            peak: peak.clone(),
            sleep_ms: 50,
        };

        let _ = chain(
            &provider,
            "mock-model",
            prompt,
            None,
            false,
            &executor,
            5,
            &mut |_| {},
            None,
            None,
            ParallelConfig {
                enabled: true,
                max_concurrent: Some(CAP),
            },
        )
        .await
        .unwrap();

        assert_eq!(
            peak.load(Ordering::SeqCst),
            CAP,
            "expected peak concurrency == cap, peak saturation"
        );
    }

    #[tokio::test]
    async fn chain_sequential_when_disabled() {
        let provider = MockProvider::new(vec![
            multi_tool_call_response(5),
            text_response("Done!"),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);
        let live = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let executor = ConcurrencyProbe {
            live: live.clone(),
            peak: peak.clone(),
            sleep_ms: 20,
        };

        let _ = chain(
            &provider,
            "mock-model",
            prompt,
            None,
            false,
            &executor,
            5,
            &mut |_| {},
            None,
            None,
            ParallelConfig {
                enabled: false,
                max_concurrent: None,
            },
        )
        .await
        .unwrap();

        assert_eq!(
            peak.load(Ordering::SeqCst),
            1,
            "expected peak == 1 when parallel dispatch is disabled"
        );
    }

    #[tokio::test]
    async fn chain_single_call_is_sequential() {
        // One tool call: the single-call fast path should kick in and peak == 1.
        let provider = MockProvider::new(vec![
            tool_call_response("test_tool", "tc_0", "{}"),
            text_response("Done!"),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);
        let live = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let executor = ConcurrencyProbe {
            live: live.clone(),
            peak: peak.clone(),
            sleep_ms: 20,
        };

        let _ = chain(
            &provider,
            "mock-model",
            prompt,
            None,
            false,
            &executor,
            5,
            &mut |_| {},
            None,
            None,
            ParallelConfig {
                enabled: true,
                max_concurrent: None,
            },
        )
        .await
        .unwrap();

        assert_eq!(
            peak.load(Ordering::SeqCst),
            1,
            "expected peak == 1 on single-call fast path"
        );
    }

    #[tokio::test]
    async fn chain_passes_options_to_every_iteration() {
        let provider = MockProvider::new(vec![
            tool_call_response("test_tool", "tc_1", "{}"),
            text_response("Done!"),
        ]);
        let prompt = Prompt::new("Go")
            .with_tools(vec![make_tool()])
            .with_option("max_tokens", serde_json::json!(50));

        let _ = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        let prompts = provider.captured_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 2);
        for prompt in prompts.iter() {
            assert_eq!(prompt.options.get("max_tokens"), Some(&serde_json::json!(50)));
        }
    }

    #[tokio::test]
    async fn chain_passes_attachments_to_every_iteration() {
        let provider = MockProvider::new(vec![
            tool_call_response("test_tool", "tc_1", "{}"),
            text_response("Done!"),
        ]);
        let image = crate::Attachment {
            mime_type: Some("image/png".into()),
            source: crate::AttachmentSource::Url("https://example.com/a.png".into()),
        };
        let prompt = Prompt::new("Describe")
            .with_tools(vec![make_tool()])
            .with_attachments(vec![image.clone()]);

        let _ = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        let prompts = provider.captured_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 2);
        for prompt in prompts.iter() {
            assert_eq!(prompt.attachments, vec![image.clone()]);
        }
    }

    /// Insert a stop reason before the trailing `Done`.
    fn with_stop(mut chunks: Vec<Chunk>, reason: StopReason) -> Vec<Chunk> {
        chunks.insert(chunks.len() - 1, Chunk::Stop(reason));
        chunks
    }

    #[tokio::test]
    async fn chain_result_reports_stop_reason() {
        let provider = MockProvider::new(vec![
            with_stop(tool_call_response("test_tool", "tc_1", "{}"), StopReason::ToolUse),
            with_stop(text_response("Done!"), StopReason::EndTurn),
        ]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        assert_eq!(result.stop_reason, Some(StopReason::EndTurn));
    }

    #[tokio::test]
    async fn chain_does_not_run_tools_after_max_tokens() {
        // The arguments were cut off mid-JSON, so the call must not run.
        let provider = MockProvider::new(vec![with_stop(
            tool_call_response("test_tool", "tc_1", "{\"path\": \"/tm"),
            StopReason::MaxTokens,
        )]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        assert!(result.tool_results.is_empty());
        assert_eq!(provider.call_count.load(Ordering::SeqCst), 1);
        assert_eq!(result.stop_reason, Some(StopReason::MaxTokens));
    }

    #[tokio::test]
    async fn chain_does_not_run_tools_after_refusal() {
        let provider = MockProvider::new(vec![with_stop(
            tool_call_response("test_tool", "tc_1", "{}"),
            StopReason::Refusal,
        )]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        assert!(result.tool_results.is_empty());
        assert_eq!(provider.call_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn chain_drops_cut_off_tool_calls_from_history_and_chunks() {
        let response = vec![
            Chunk::Text("Let me check. ".into()),
            Chunk::ToolCallStart { name: "test_tool".into(), id: Some("tc_1".into()) },
            Chunk::ToolCallDelta { content: "{\"path\": \"/tm".into() },
            Chunk::Stop(StopReason::MaxTokens),
            Chunk::Done,
        ];
        let provider = MockProvider::new(vec![response]);
        let prompt = Prompt::new("Go").with_tools(vec![make_tool()]);

        let result = chain(
            &provider, "mock-model", prompt, None, false,
            &MockExecutor, 5, &mut |_| {}, None, None,
            ParallelConfig::default(),
        ).await.unwrap();

        // A call without a matching result would make the next request invalid.
        let last = result.messages.last().unwrap();
        assert_eq!(last.role, crate::Role::Assistant);
        assert_eq!(last.content, "Let me check. ");
        assert!(last.tool_calls.is_empty());
        assert_eq!(
            result.chunks,
            vec![
                Chunk::Text("Let me check. ".into()),
                Chunk::Stop(StopReason::MaxTokens),
                Chunk::Done,
            ]
        );
    }

    // --- Malformed tool arguments ---

    /// Counts how often a tool runs.
    #[derive(Default)]
    struct CountingExecutor(AtomicUsize);

    #[cfg_attr(not(target_arch = "wasm32"), async_trait)]
    #[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
    impl ToolExecutor for CountingExecutor {
        async fn execute(&self, call: &ToolCall) -> ToolResult {
            self.0.fetch_add(1, Ordering::SeqCst);
            MockExecutor.execute(call).await
        }
    }

    /// Run a chain on one complete reply. Returns the outcome and the number of
    /// tool runs.
    async fn run_counting_tools(reply: Vec<Chunk>) -> (crate::Result<ChainResult>, usize) {
        let provider = MockProvider::new(vec![with_stop(reply, StopReason::ToolUse)]);
        let executor = CountingExecutor::default();
        let result = chain(
            &provider, "mock-model", Prompt::new("Go").with_tools(vec![make_tool()]), None, false,
            &executor, 1, &mut |_| {}, None, None, ParallelConfig::default(),
        ).await;
        (result.map_err(LlmError::from), executor.0.into_inner())
    }

    #[tokio::test]
    async fn chain_fails_on_malformed_tool_arguments() {
        let (result, runs) =
            run_counting_tools(tool_call_response("test_tool", "tc_1", "{\"lab")).await;
        assert_eq!(runs, 0, "the tool ran");
        let Err(LlmError::Provider(message)) = result else {
            panic!("expected a provider error");
        };
        assert!(
            message.starts_with("the arguments of tool call \"test_tool\" are not valid JSON: "),
            "{message}"
        );
    }

    #[tokio::test]
    async fn one_malformed_call_stops_the_others() {
        let mut reply = tool_call_response("test_tool", "tc_1", "{}");
        reply.pop(); // `Done`
        reply.extend(tool_call_response("test_tool", "tc_2", "{\"lab"));
        let (result, runs) = run_counting_tools(reply).await;
        assert_eq!(runs, 0, "a tool ran");
        assert!(matches!(result, Err(LlmError::Provider(_))));
    }

    /// Arguments, then a call that has none of its own.
    fn arguments_before_call(arguments: &str) -> Vec<Chunk> {
        let mut reply = tool_call_response("test_tool", "tc_1", "");
        reply.insert(0, Chunk::ToolCallDelta { content: arguments.into() });
        reply
    }

    #[tokio::test]
    async fn chain_fails_on_arguments_before_any_call() {
        let (result, runs) =
            run_counting_tools(arguments_before_call("{\"label\":\"stray\"}")).await;
        assert_eq!(runs, 0, "the tool ran");
        assert_eq!(
            result.err().map(|e| e.to_string()).as_deref(),
            Some("provider error: received tool call arguments before the start of a call")
        );
    }

    #[tokio::test]
    async fn empty_arguments_before_a_call_are_ignored() {
        let (result, runs) = run_counting_tools(arguments_before_call("")).await;
        assert!(result.is_ok());
        assert_eq!(runs, 1);
    }

    #[tokio::test]
    async fn chain_does_not_run_a_tool_that_was_not_offered() {
        let (result, runs) = run_counting_tools(tool_call_response("other", "tc_1", "{}")).await;
        assert_eq!(runs, 0, "the tool ran");
        let tool_result = &result.unwrap().tool_results[0];
        assert_eq!(tool_result.error.as_deref(), Some("unknown tool: other"));
        assert_eq!(tool_result.tool_call_id.as_deref(), Some("tc_1"));
    }

    #[tokio::test]
    async fn unoffered_call_does_not_stop_the_others() {
        let mut reply = tool_call_response("other", "tc_1", "{}");
        reply.pop(); // `Done`
        reply.extend(tool_call_response("test_tool", "tc_2", "{}"));
        let (result, runs) = run_counting_tools(reply).await;
        assert_eq!(runs, 1);
        let results = result.unwrap().tool_results;
        let errors: Vec<_> = results.iter().map(|r| r.error.as_deref()).collect();
        assert_eq!(errors, [Some("unknown tool: other"), None]);
    }

    /// Run a chain whose replies are `replies` and expect it to fail.
    async fn failed_chain(replies: Vec<Vec<Chunk>>) -> ChainError {
        chain(
            &MockProvider::new(replies), "mock-model",
            Prompt::new("Go").with_tools(vec![make_tool()]), None, false,
            &MockExecutor, 5, &mut |_| {}, None, None, ParallelConfig::default(),
        ).await.unwrap_err()
    }

    #[tokio::test]
    async fn chain_error_keeps_completed_iterations() {
        let error = failed_chain(vec![
            tool_call_response("test_tool", "tc_1", "{}"),
            tool_call_response("test_tool", "tc_2", "{\"lab"),
        ])
        .await;
        assert!(matches!(error.source, LlmError::Provider(_)));
        let completed = error.completed.expect("the first iteration is lost");
        assert_eq!(completed.tool_results.len(), 1);
        assert_eq!(crate::stream::collect_tool_calls(&completed.chunks).len(), 1);
        assert_eq!(completed.messages.last().unwrap().role, Role::Tool);
    }

    #[tokio::test]
    async fn chain_error_without_tool_runs_keeps_nothing() {
        let error = failed_chain(vec![tool_call_response("test_tool", "tc_1", "{\"lab")]).await;
        assert!(error.completed.is_none());
    }

    // --- Schema with tools ---

    /// Text, then a tool call in the same reply. Uses 15 tokens.
    fn text_then_tool_call(text: &str) -> Vec<Chunk> {
        let mut chunks = tool_call_response_with_usage("test_tool", "tc_1", "{}", 10, 5);
        chunks.insert(0, Chunk::Text(text.into()));
        chunks
    }

    /// Run a chain with one tool. Returns the result and the text that
    /// `on_chunk` saw.
    async fn run_with_tool(
        prompt: Prompt,
        responses: Vec<Vec<Chunk>>,
        chain_limit: usize,
        budget: Option<u64>,
    ) -> (ChainResult, String) {
        let provider = MockProvider::new(responses);
        let mut streamed = String::new();
        let result = chain(
            &provider, "mock-model", prompt.with_tools(vec![make_tool()]), None, false,
            &MockExecutor, chain_limit,
            &mut |c| {
                if let Chunk::Text(t) = c {
                    streamed.push_str(t);
                }
            },
            None, budget, ParallelConfig::default(),
        ).await.unwrap();
        (result, streamed)
    }

    fn schema_prompt() -> Prompt {
        Prompt::new("Go").with_schema(serde_json::json!({"type": "object"}))
    }

    #[tokio::test]
    async fn chain_with_schema_returns_only_final_text() {
        let responses = vec![text_then_tool_call("Let me check. "), text_response("{}")];
        let (result, _) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(collect_text(&result.chunks), "{}");
    }

    #[tokio::test]
    async fn chain_with_schema_streams_only_final_text() {
        let responses = vec![text_then_tool_call("Let me check. "), text_response("{}")];
        let (_, streamed) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(streamed, "{}");
    }

    #[tokio::test]
    async fn chain_with_schema_keeps_early_text_in_history() {
        let responses = vec![text_then_tool_call("Let me check. "), text_response("{}")];
        let (result, _) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(result.messages[1].content, "Let me check. ");
        assert_eq!(result.messages[1].tool_calls.len(), 1);
    }

    #[tokio::test]
    async fn chain_with_schema_omits_tool_turn_text_at_chain_limit() {
        let responses = vec![text_then_tool_call("Let me check.")];
        let (result, streamed) = run_with_tool(schema_prompt(), responses, 1, None).await;
        assert_eq!(collect_text(&result.chunks), "");
        assert_eq!(streamed, "");
        assert_eq!(result.messages[1].content, "Let me check.");
    }

    #[tokio::test]
    async fn chain_with_schema_omits_tool_turn_text_when_budget_runs_out() {
        let responses = vec![text_then_tool_call("Let me check.")];
        let (result, streamed) = run_with_tool(schema_prompt(), responses, 5, Some(10)).await;
        assert!(result.budget_exhausted);
        assert_eq!(collect_text(&result.chunks), "");
        assert_eq!(streamed, "");
        assert_eq!(result.messages[1].content, "Let me check.");
    }

    #[tokio::test]
    async fn ensure_answer_fails_at_chain_limit() {
        let responses = vec![text_then_tool_call("Let me check.")];
        let (result, _) = run_with_tool(schema_prompt(), responses, 1, None).await;
        assert_eq!(
            result.ensure_answer().err().map(|e| e.to_string()).as_deref(),
            Some(
                "config error: no answer matching the schema: the chain limit or budget \
                 was reached while the model was still calling tools"
            )
        );
    }

    #[tokio::test]
    async fn ensure_answer_fails_when_budget_runs_out() {
        let responses = vec![text_then_tool_call("Let me check.")];
        let (result, _) = run_with_tool(schema_prompt(), responses, 5, Some(10)).await;
        assert!(result.budget_exhausted);
        assert!(matches!(result.ensure_answer(), Err(LlmError::Config(_))));
    }

    #[tokio::test]
    async fn ensure_answer_passes_with_an_answer() {
        let responses = vec![text_then_tool_call("Let me check."), text_response("{}")];
        let (result, _) = run_with_tool(schema_prompt(), responses, 2, None).await;
        assert!(result.ensure_answer().is_ok());
    }

    #[tokio::test]
    async fn ensure_answer_passes_at_chain_limit_without_schema() {
        let responses = vec![text_then_tool_call("Let me check.")];
        let (result, _) = run_with_tool(Prompt::new("Go"), responses, 1, None).await;
        assert!(result.ensure_answer().is_ok());
    }

    /// Text and a partial tool call, cut off by the token limit.
    fn cut_off_call(text: &str) -> Vec<Chunk> {
        with_stop(text_then_tool_call(text), StopReason::MaxTokens)
    }

    #[tokio::test]
    async fn chain_with_schema_omits_text_of_cut_off_tool_call() {
        let responses = vec![cut_off_call("Let me check.")];
        let (result, streamed) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(collect_text(&result.chunks), "");
        assert_eq!(streamed, "");
        assert_eq!(result.messages[1].content, "Let me check.");
    }

    #[tokio::test]
    async fn ensure_answer_fails_when_cut_off_mid_call() {
        let responses = vec![cut_off_call("Let me check.")];
        let (result, _) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(
            result.ensure_answer().err().map(|e| e.to_string()).as_deref(),
            Some(
                "config error: no answer matching the schema: the reply was cut off by \
                 the token limit (raise max_tokens)"
            )
        );
    }

    /// A reply without tool calls that ends at the token limit.
    fn text_at_the_token_limit(text: &str) -> Vec<Chunk> {
        with_stop(text_response(text), StopReason::MaxTokens)
    }

    #[tokio::test]
    async fn chain_with_schema_omits_cut_off_answer() {
        let responses = vec![text_at_the_token_limit("{\"label\": \"A")];
        let (result, streamed) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(collect_text(&result.chunks), "");
        assert_eq!(streamed, "");
        assert_eq!(result.messages[1].content, "{\"label\": \"A");
    }

    #[tokio::test]
    async fn ensure_answer_fails_when_answer_is_cut_off() {
        let responses = vec![text_at_the_token_limit("{\"label\": \"A")];
        let (result, _) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(
            result.ensure_answer().err().map(|e| e.to_string()).as_deref(),
            Some(
                "config error: no answer matching the schema: the reply was cut off by \
                 the token limit (raise max_tokens)"
            )
        );
    }

    #[tokio::test]
    async fn complete_answer_at_the_token_limit_passes() {
        let responses = vec![text_at_the_token_limit("{\"label\": \"A\"}")];
        let (result, streamed) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert!(result.ensure_answer().is_ok());
        assert_eq!(collect_text(&result.chunks), "{\"label\": \"A\"}");
        assert_eq!(streamed, "{\"label\": \"A\"}");
    }

    #[tokio::test]
    async fn ensure_answer_fails_when_the_limit_leaves_no_text() {
        // Thinking can use up the whole limit.
        let responses = vec![with_stop(vec![Chunk::Done], StopReason::MaxTokens)];
        let (result, _) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(
            result.ensure_answer().err().map(|e| e.to_string()).as_deref(),
            Some(
                "config error: no answer matching the schema: the reply was cut off by \
                 the token limit (raise max_tokens)"
            )
        );
    }

    #[tokio::test]
    async fn chain_with_schema_omits_blank_answer() {
        let responses = vec![text_then_tool_call("Let me check."), text_response(" \n")];
        let (result, streamed) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(collect_text(&result.chunks), "");
        assert_eq!(streamed, "");
        assert_eq!(result.messages.last().unwrap().content, " \n");
    }

    #[tokio::test]
    async fn ensure_answer_fails_when_the_answer_is_blank() {
        let responses = vec![text_then_tool_call("Let me check."), text_response(" \n")];
        let (result, _) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(
            result.ensure_answer().err().map(|e| e.to_string()).as_deref(),
            Some(
                "config error: no answer matching the schema: the model returned an empty reply"
            )
        );
    }

    const WRAPPED_JSON: &str = "Here you go: {\"label\": \"A\"}";

    #[tokio::test]
    async fn chain_with_schema_omits_an_answer_that_is_not_json() {
        let responses = vec![text_then_tool_call("Let me check."), text_response(WRAPPED_JSON)];
        let (result, streamed) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(collect_text(&result.chunks), "");
        assert_eq!(streamed, "");
        assert_eq!(result.messages.last().unwrap().content, WRAPPED_JSON);
    }

    #[tokio::test]
    async fn ensure_answer_fails_when_the_answer_is_not_json() {
        let responses = vec![text_then_tool_call("Let me check."), text_response(WRAPPED_JSON)];
        let (result, _) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(
            result.ensure_answer().err().map(|e| e.to_string()).as_deref(),
            Some("config error: no answer matching the schema: the reply is not valid JSON")
        );
    }

    #[tokio::test]
    async fn reply_text_returns_a_failed_answer() {
        let responses = vec![text_then_tool_call("Let me check."), text_response(WRAPPED_JSON)];
        let (result, _) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert_eq!(result.reply_text(), WRAPPED_JSON);
    }

    #[tokio::test]
    async fn reply_text_is_the_output_when_there_is_an_answer() {
        let responses = vec![text_then_tool_call("Let me check. "), text_response("{}")];
        let (result, _) = run_with_tool(schema_prompt(), responses.clone(), 5, None).await;
        assert_eq!(result.reply_text(), "{}");
        let (result, _) = run_with_tool(Prompt::new("Go"), responses, 5, None).await;
        assert_eq!(result.reply_text(), "Let me check. {}");
    }

    #[tokio::test]
    async fn reply_text_ignores_the_prompt_history() {
        let prompt = schema_prompt()
            .with_messages(vec![Message::assistant("Old answer."), Message::user("Go")]);
        let (result, _) = run_with_tool(prompt, vec![], 0, None).await;
        assert!(result.missing_answer.is_some());
        assert_eq!(result.reply_text(), "");
    }

    #[tokio::test]
    async fn cut_off_call_without_schema_keeps_its_text() {
        let responses = vec![cut_off_call("Let me check.")];
        let (result, streamed) = run_with_tool(Prompt::new("Go"), responses, 5, None).await;
        assert!(result.ensure_answer().is_ok());
        assert_eq!(collect_text(&result.chunks), "Let me check.");
        assert_eq!(streamed, "Let me check.");
    }

    #[tokio::test]
    async fn ensure_answer_passes_after_refusal() {
        let refusal = with_stop(text_then_tool_call("I can't."), StopReason::Refusal);
        let (result, _) = run_with_tool(schema_prompt(), vec![refusal], 1, None).await;
        assert!(result.ensure_answer().is_ok());
        assert_eq!(collect_text(&result.chunks), "I can't.");
    }

    #[tokio::test]
    async fn ensure_answer_passes_after_blank_refusal() {
        let refusal = with_stop(vec![Chunk::Done], StopReason::Refusal);
        let responses = vec![text_then_tool_call("Let me check."), refusal];
        let (result, _) = run_with_tool(schema_prompt(), responses, 5, None).await;
        assert!(result.ensure_answer().is_ok());
    }

    #[tokio::test]
    async fn blank_reply_without_schema_passes() {
        let responses = vec![text_then_tool_call("Let me check."), text_response(" \n")];
        let (result, streamed) = run_with_tool(Prompt::new("Go"), responses, 5, None).await;
        assert!(result.ensure_answer().is_ok());
        assert_eq!(streamed, "Let me check. \n");
    }

    #[tokio::test]
    async fn chain_without_schema_streams_text_from_every_iteration() {
        let responses = vec![text_then_tool_call("Let me check. "), text_response("Done.")];
        let (result, streamed) = run_with_tool(Prompt::new("Go"), responses, 5, None).await;
        assert_eq!(collect_text(&result.chunks), "Let me check. Done.");
        assert_eq!(streamed, "Let me check. Done.");
    }
}
