# Implementation Notes

Pitfall journal — gotchas and workarounds discovered during implementation. For current types, APIs, and conventions see [CLAUDE.md](../CLAUDE.md). For design rationale see [architecture.md](design/architecture.md). For status and roadmap see [roadmap.md](roadmap.md).

---

## Serde & serialization

**LineRecord tagged enum + flatten.** `LineRecord` uses `#[serde(tag = "type")]` to dispatch `"conversation"` vs `"response"`. `ResponseRecord` uses `#[serde(flatten)]` on its inner `Response` to keep fields at the top level. The `Response` variant is `Box<ResponseRecord>` to satisfy clippy's `large_enum_variant` lint.

**ContentBlock fields must all be optional.** Anthropic's `ContentBlock` serves both `text` and `tool_use` blocks. An enum would conflict with `#[serde(untagged)]` on `MessageContent`. All fields are `Option` with `skip_serializing_if` — verbose but avoids serde ambiguity.

**Prompt.tool_calls backward compat.** Adding `tool_calls: Vec<ToolCall>` with `#[serde(default)]` maintains backward-compatible deserialization for existing log files.

**ProtocolChunk parallels Chunk.** `Chunk` is an internal streaming type without `Serialize`/`Deserialize` — intentionally, to avoid a cross-cutting serde concern on all crates. The subprocess protocol needs serializable chunks for JSONL, so `ProtocolChunk` is a parallel enum with serde derives and `From`/`Into` conversions.

---

## Provider-specific pitfalls

**Anthropic model IDs: use aliases, not snapshot dates.** Model IDs come as aliases (`claude-sonnet-4-6`) and dated snapshots (`claude-sonnet-4-6-20250514`). The initial implementation used speculative snapshot dates that didn't exist, causing cryptic API rejections. Lesson: use alias-form IDs for provider model lists; let users pass specific snapshots via `-m`.

**Anthropic structured output with tools needs the whole reply before printing.** `--schema` is sent as `output_config.format`, and the JSON comes back in ordinary text blocks. It replaced a forced `_schema_output` tool, which the Claude 5 models reject. Text blocks have a catch: a model may also write a remark such as "Let me check" before a tool call, and that text would land in front of the JSON. Whether a reply has tool calls is only known once it completes, so with both a schema and tools `chain()` holds each iteration's chunks and drops the text if there are any. The cost is that `--schema` with `-T` prints its JSON at the end instead of streaming it. The message history keeps the early text.

**A failed chain can have run tools.** An error in a later iteration, such as an HTTP 429 or malformed arguments, used to discard the completed iterations. Nothing was logged, although a tool may have sent a mail or written a file. `chain()` now returns a `ChainError` that holds the completed iterations if any of them ran a tool. It converts into `LlmError`, so `?` still works, but code that logs should use `ChainError::split()`: it returns the work to log and the error to return afterwards, and covers a missing schema answer too. The reply that failed is not logged. If the log itself cannot be written, that is only a warning, so it does not hide the error of the chain. The bindings do not keep the log yet ([#12](https://github.com/tlkahn/llm-rs/issues/12), [#13](https://github.com/tlkahn/llm-rs/issues/13)).

**Reject an invalid `max_tokens`.** Both HTTP providers read it with `as_u64()`, which gives nothing for `100.0` or `"lots"`. The option was then ignored without a message: Claude got the default of 32,000 and OpenAI got no limit. `max_tokens_option()` in `llm-core` accepts whole numbers, also in float form, and returns an error for anything else. `validate()` calls it, so nothing is sent. `null` still means that the option is not set.

**Send tool errors to the model.** A failed tool has an empty `output` and its message in `error`. Both HTTP providers used to send only `output`, so the model got an empty result. OpenAI has no error flag, so the failure looked like a success there. `ToolResult::content()` now picks the text to send: the output, or the error if there is none.

**Run only the tools that the prompt offered.** The tool name in a call comes from the model, and `CliToolExecutor` knows every built-in tool and every `llm-tool-*` on `PATH`, not only those selected with `-T`. A reply could therefore run a tool that the user never enabled. `chain()` now checks each name against the tools of the prompt before it calls the executor, so the CLI and both bindings are covered. A name that was not offered gives the model the error `unknown tool: <name>`, the same as a made-up one. The chain goes on, because models do correct such mistakes.

**A schema chain can stop without an answer.** If the chain limit or the budget is reached while the model is still calling tools, there is no JSON to return. The first version returned the remark from the last reply, with exit code 0. Dropping the text is not enough, because callers would get an empty string and no error. `ChainResult::ensure_answer()` returns an error in this case, and code that sends a schema through `chain()` must call it. It is called after logging, because the tools did run. The CLI exits with code 2, since the fix is to raise `--chain-limit`. Without a schema, reaching the limit is still not an error. The same applies when `max_tokens` cuts a reply off during a tool call. `chain()` drops the partial call, so the turn looks like a final answer, and the remark before the call used to be printed with exit code 0. `chain()` now checks for a call before dropping it, and `ensure_answer()` tells the user to raise `max_tokens`. An answer that the limit cuts off, such as `{"label": "A`, is handled the same way: the text is dropped from the output and kept in the message history. `ChainResult::reply_text()` returns it for the log, or `llm prompt -c` could not show the model the answer it has to fix. It looks only at replies of this chain: with `--chain-limit 0` there are none, and the last reply of the earlier conversation used to be logged again. The stop reason alone does not decide this, because a reply can hit the limit right after its closing brace. Only text that does not parse as JSON counts as cut off. An empty reply is also an error: Claude sometimes ends its turn with no text, particularly after tool results, and callers used to get an empty string with exit code 0. So is a reply that is not a single JSON document, such as `Here you go: {"label": "A"}` or JSON in a code fence. Providers that ignore the schema can send those, and printing them with exit code 0 only moves the failure to the caller's JSON parser. Only the syntax is checked, not the schema. `ChainResult::missing_answer` records which of the four causes applies. An empty reply at the token limit still counts as cut off, because raising `max_tokens` is the fix. `--schema` without `-T` does not go through `chain()` and still accepts all of these (see [#11](https://github.com/tlkahn/llm-rs/issues/11)). A refusal keeps its text and is not an error, even if it is empty.

**A stream that ends is not always complete.** A connection can close cleanly partway through a reply, and Anthropic can send an `error` event after the reply has started. Treating that as the end let a tool run with arguments that never arrived: `{}`, the same as a call that has none. Both HTTP providers now end the stream with an error, and no `Chunk::Done`, unless they saw a stop reason or the end marker (`message_stop`, `[DONE]`). A stop reason alone is enough if no content follows it, so a compatible server that leaves out the marker still works. A blank stop reason does not count, because some servers send `""` instead of `null` while the reply is still running. It is ignored, so it also cannot replace a real reason such as `length` that came before it. Any other unknown reason is passed on as `StopReason::Other`. A stop reason also covers only what came before it. LiteLLM can send an early `finish_reason` and the tool call after it, so content after a stop reason needs a new one, or the end marker. The early reason is still remembered, because forgetting `length` would let a cut-off call run. Usage and empty deltas do not count as content. For external providers, a non-zero exit is an error even after chunks were sent. `chain()` stops on a stream error before it runs any tools. A complete reply can still hold broken arguments, such as `{"lab`. They used to become `null`, and the tool ran with that. `chain()` now returns an error that names the call, before any tool of that reply runs. The check is in `chain()` and not in the HTTP providers, because an external provider can send broken arguments too. It looks at the parse result and not at the value, because a server can send the literal text `null`, which is valid JSON and still reaches the tool. Arguments that come before any call are an error for the same reason: they used to end up in the next call. `collect_tool_calls()` keeps turning broken arguments into `null`, so use it for logs and output only.

**Claude tool input can come with the block start.** Claude sends `input: {}` in `content_block_start` and the arguments as deltas. A compatible server may put the whole input in the block start and send no deltas. Ignoring it ran the tool with `{}`. The Anthropic provider now remembers such an input and uses it when the block ends, unless deltas arrived. A `ping` can come between the start and the first delta, so it does not count as the end. This was tested with a mock server only.

**OpenAI tool calls can arrive interleaved.** Each streamed argument fragment carries the index of its call, but `Chunk::ToolCallDelta` has no index and belongs to the latest `ToolCallStart`. Passing fragments straight on gave one call `{}` and the other broken JSON when two calls started before their arguments arrived. The OpenAI provider now collects calls by index and emits them whole, once the reply is complete and before `Chunk::Stop`, so tool-call chunks no longer arrive live. Text still streams. The index alone is not enough, because some compatible servers send index 0 for every call. A fragment belongs to the call with its index and ID, if their names do not differ. Otherwise it belongs to the latest call with its index, unless both have an ID or both have a name. Anything else starts a new call. Empty IDs and names count as missing. This covers servers that repeat the ID and name with every fragment, send an empty name on later ones, or send the ID and the name separately (reported for Azure OpenAI through LiteLLM). Earlier versions went by the name first and got these cases wrong one at a time: a tool ran twice, ran with another call's arguments, or lost its ID. A name that is repeated without any ID still starts a new call, because it looks the same as two separate calls from a server that always sends index 0. Arguments that end up in a call without a name are an error, because dropping them would run a tool with `{}`. This was seen with a mock server only, not from OpenAI itself.

**Anthropic tool results go in user role.** Unlike OpenAI's `"role": "tool"`, Anthropic requires tool results in a `"role": "user"` message with `tool_result` content blocks. `Message::tool_results()` uses `Role::Tool` abstractly; the Anthropic conversation builder remaps it.

**resolve_key() fails for keyless providers.** When `provider.needs_key()` returns `None`, the code mapped it to `""` via `.unwrap_or("")`, then `resolve_key("", ...)` failed. Fix: skip `resolve_key()` entirely when the provider doesn't need a key and no `--key` flag is given. Change key from `String` to `Option<String>`. This never appeared in phases 1-3 because both compiled-in providers always require keys.

---

## Chain loop

**System prompt preservation.** The chain loop builds a new `Prompt` each iteration with fresh tool_calls/tool_results. An early bug dropped the system prompt by not re-applying `with_system()`. Fixed by carrying forward `current_prompt.system`.

**Surface tool results, not just chunks.** The initial `chain()` returned `Vec<Chunk>`, so logged responses had `tool_results: []` even though tools executed successfully — results were consumed into the next prompt and discarded. Fix: `ChainResult { chunks, tool_results }` accumulates across iterations. This bug lived in the seam between `chain()` (llm-core) and `run()` (llm-cli). Unit tests missed it because they don't touch the logging layer; a live smoke test (`llm "What time is it?" -T llm_time`) caught it.

**History accumulation across iterations.** The Phase 2 chain loop rebuilt the prompt each iteration with only the latest tool_calls/tool_results, so iteration 3 had no memory of iteration 1. Fix: maintain a `Vec<Message>` that grows across iterations. Provider conversation paths dispatch on `prompt.messages.is_empty()` — empty uses the existing single-turn path, non-empty uses the multi-turn path, keeping all existing tests green.

---

## CLI workarounds

**Clap default subcommand via argv rewriting.** Clap has no native default subcommand. `main.rs::rewrite_args()` inserts `"prompt"` at position 1 when the first arg isn't a known subcommand or global flag. When no args and stdin is piped, also inserts `"prompt"`.

**Config mutation via toml::Table.** `llm models default <model>` uses `toml::Table` read-modify-write to preserve unknown fields, avoiding `Config` serde roundtrip that could drop unknown keys. Phase 3 added `Config::save()` for `logs on/off` because that modifies a typed boolean field.

**`--messages -` conflicts with stdin prompt text.** Both `--messages -` and `resolve_prompt_text()` try to read stdin. Fix: `skip_stdin` parameter prevents double-reading.

**`--json` disables streaming.** When `--json` is set, streaming is forced off and the chunk callback suppressed. The full response is buffered, then a JSON envelope emitted.

---

## wasm32 platform abstraction

Surgical cfg-gating — `llm-core` had `tokio` as a dependency but never used it in production code. The actual platform-dependent code was 3 lines in `llm-openai`.

| Location | Native | wasm32 | Why |
|----------|--------|--------|-----|
| `ResponseStream` type alias | `+ Send` | no `Send` | wasm32 is single-threaded; web-sys types aren't `Send` |
| `Provider` trait bounds | `Send + Sync`, `#[async_trait]` | no bounds, `#[async_trait(?Send)]` | Same |
| Streaming spawn | `tokio::spawn` | `wasm_bindgen_futures::spawn_local` | Different runtimes |

**`futures::channel::mpsc` everywhere, not just wasm32.** Unconditional switch from `tokio::sync::mpsc` avoids duplicating the SSE parsing loop. `futures::channel::mpsc::Receiver` implements `Stream` directly, eliminating `ReceiverStream`. Backpressure equivalent at buffer size 32.

**`cfg_attr` for impl blocks, duplication for trait.** The `Provider` trait must be duplicated across two cfg blocks because `#[async_trait]` and `#[async_trait(?Send)]` are different proc macro invocations. Impl blocks use `#[cfg_attr]` to avoid body duplication.

---

## Python / PyO3

**`Mutex` wrapper for PyO3 `Sync` requirement.** `prompt_stream()` returns a `ChunkIterator` backed by `std::sync::mpsc::Receiver`. The `Receiver` must be wrapped in `Mutex` because PyO3 requires `Sync` on `#[pyclass]` structs.

---

## Subprocess extensibility

**`providers()` had to become async.** `block_on` panics inside a tokio runtime. Subprocess discovery uses `tokio::process::Command`, so `providers()` became async and all callers now `.await` it. `models::run` also became async as a consequence.

**ExternalToolExecutor ownership across chat turns.** Moving it into `CliToolExecutor::with_external()` transfers ownership, making it unavailable for the next REPL turn. Fix: create the `CliToolExecutor` once before the loop and reuse it.

**PATH scanning deduplication.** The same binary in multiple PATH directories must return only the first occurrence (matching `which` semantics). A `HashSet<String>` tracks seen filenames.

**Drain stderr while a provider streams.** A pipe holds only a limited amount, so a process that writes a lot of stderr blocks until someone reads it. Reading stderr after stdout closes is therefore a deadlock: the process never gets to close stdout. `StderrDrain` reads it from the moment the process starts and keeps the last 8 KiB for the error message. A second trap is that a background process can inherit stderr and keep it open long after the provider exits, so waiting for the end of stderr (as `wait_with_output()` does) delays the reply. The streaming path waits for the process itself, ignores stderr on success, and waits at most 500 ms for the rest of it on failure. Dropping a `StderrDrain` stops its reader. A dropped `JoinHandle` only detaches its task, so at first each reply in `llm chat` left a reader and an open pipe behind while such a background process ran. The cost is that the background process gets a broken pipe if it writes to stderr after that, which already happened when the CLI exited. The non-streaming path still uses `wait_with_output()`, which reads both pipes at once but does wait for such a background process. There is no time limit, so a process that never ends makes the CLI hang. External tools wait the same way, up to their 30 s timeout. Both are tracked in [#40](https://github.com/tlkahn/llm-rs/issues/40), and the specs tell authors to redirect the output of background processes.

**Arguments-only stdin for tools.** The tool protocol sends only `arguments` JSON, not the full `ToolCall` envelope. Simpler for tool implementors — they don't parse a wrapper.

---

## Testing patterns

**Wiremock mock ordering for multi-step chains.** Wiremock's priority is bottom-up: later-registered mocks have higher priority. Pattern: register the default (final text) response first, then register the tool-call response with `up_to_n_times(1)`.

**`assert_cmd` may not capture stderr from async code.** A test for `--tools-debug` stderr showed empty stderr even though the tool chain ran. Potentially related to `assert_cmd` + `tokio::main` interaction. Workaround: test chain mechanics without depending on stderr capture.

**Shell script fixtures for subprocess testing.** Scripts in `tests/fixtures/bin/` implement the full tool/provider protocol, testing the actual subprocess boundary. Scripts use `python3 -c` for JSON parsing.

**Schema ID uses SipHash not blake2.** `std::hash::DefaultHasher` formatted as 16-char hex, avoiding `blake2` + `hex` deps. IDs won't match Python `llm`'s blake2b output — cross-tool compatibility was not required.

**Never change `PATH` in the test process.** Rust runs unit tests in parallel threads, and `temp_env` only coordinates with other `temp_env` callers. While a discovery test had `PATH` pointing at its fixture directory, a script started by another test inherited that `PATH` and could not find `python3` or `sleep`. `scan_path` therefore takes the search path as an argument, and only `discover_tools` / `discover_providers` read `PATH`. The integration tests cover those two by setting `PATH` on the child process.

**Write test scripts with `write_script`.** If the test process holds a script open for writing while another thread starts a process, that process briefly inherits the descriptor and Linux refuses to run the script with "Text file busy". The helper in `subprocess/test_util.rs` writes from a child process instead.

---

## Budget tracking

**Budget check position in the loop.** Budget is checked after collecting usage for iteration N but *before* executing that iteration's tool calls. When budget is exceeded, the tool calls from the final iteration go unexecuted — the chain breaks before dispatching them. This matches chain_limit behavior (reaching the limit also skips tool execution for the last iteration's calls). The alternative — checking after tool execution — would mean the budget controls how many tool *results* you get, not how many LLM calls you make, which is counterintuitive for token budget accounting.

**`Option<Usage>` move in `.or_else()`.** `turn_total_usage.or_else(|| collect_usage(&chunks))` moves `turn_total_usage` because `Option::or_else` takes `self` by value. If you need the value again later (e.g., for session accumulation *and* logging), clone before the `.or_else()` call. This bit chat.rs where the same usage was needed for both session accumulation and the log `Response`.

---

## Verbose observability

**`on_event` as `Option<&mut dyn FnMut>`.** Avoids heap allocation. `None` means zero overhead. The `let mut on_event = on_event;` rebinding is needed because `Option<&mut dyn FnMut>` requires the outer binding to be mutable for `if let Some(cb) = &mut on_event`.

**Per-iteration `collect_usage()` before `all_chunks.extend()`.** Moving chunks into `all_chunks` consumes them; collect usage first. The `usage.clone()` in `IterationEnd` is cheap (`Option<Usage>`).

**`format_chain_event` shared via `pub(crate)` on prompt module.** Called from `chat` and `agent` via `super::prompt::format_chain_event()`. `find_provider()` and `resolve_prompt_text()` are also `pub(crate)` in prompt, reused by agent. `chat.rs` had its own duplicate `find_provider()` which was removed. A shared `helpers.rs` module would be premature — move them when the third copy appears.

---

## Dry-run mode

**Reorder tool resolution + prompt build before `resolve_key`.** Phase 8's `--dry-run` needs to skip API key lookup so it runs without any credentials set. In Phase 5 the order was `resolve_key` → tool resolution → prompt build → `chain()`. Moving tools + prompt build above `resolve_key` lets the dry-run branch fall through all validation (agent file, model, provider, tools) and return before touching the keystore. Non-dry-run paths see no behavior change since every step after key resolution was already independent of `key`.

**`Prompt` serializes as `text`, not `prompt`.** Integration tests for `-v`/`-vv` Prompt JSON dump initially asserted on a `"prompt"` field name. The `Prompt` struct's text field is named `text` and serde serializes the field name as-is, so the top-level JSON key is `"text"`. Caught by the first test run. No rename — the existing wire format is load-bearing for log deserialization.

**Tool source classification piggybacks on existing resolution loop.** Rather than re-classifying tools for the dry-run report, `run_agent` now builds a parallel `Vec<ToolEntry>` in the same loop that separates builtins from externals. Order is preserved (builtins first, then externals in discovery order) since that mirrors how `tools` itself is assembled. External tool discovery still runs under dry-run so unknown tool names fail fast with the same error as normal runs.

---

## Parallel tool execution

**Eagerly collect per-call futures into a `Vec` before driving them.** The natural shape for bounded concurrency is `stream::iter(calls.iter()).map(|c| executor.execute(c)).buffered(n)`, but this trips the borrow checker: the stream holds `&executor` and `&calls` across awaits via the elided lifetimes inside the `async_trait`-returned boxed future, and the chained `.map().buffered()` defeats lifetime elision. The fix is a two-step shape:

```rust
let futs: Vec<_> = calls.iter().map(|c| executor.execute(c)).collect();
match parallel.max_concurrent {
    Some(n) if n > 0 => stream::iter(futs).buffered(n).collect::<Vec<_>>().await,
    _ => future::join_all(futs).await,
}
```

Collecting first places every borrow under one unified lifetime tied to the enclosing `async fn`, and both dispatch backends become single expressions. Also: we picked `futures::future::join_all` / `stream::buffered` over `tokio::task::JoinSet` — `JoinSet` would require `'static` futures (forcing an `Arc<dyn ToolExecutor>` signature change on every caller) and a new `tokio` dep in `llm-core`, for no real win since tool work is I/O-bound and not CPU-bound.

**`--tools-approve` must force sequential dispatch.** `CliToolExecutor` prompts on stdin before running each tool when `--tools-approve` is set. If parallel dispatch were allowed, multiple concurrent tool calls would race to read from the same stdin and interleave their approval prompts unreadably. The agent/prompt/chat handlers check `args.tools_approve` when building `ParallelConfig` and unconditionally set `enabled = false` — tested explicitly via dry-run JSON on `agent run` so a future refactor cannot regress it silently.

**Known caveat: `--tools-debug` stdout interleaves under parallel dispatch.** `CliToolExecutor` prints `running tool X` / `tool X returned` lines from inside `execute()`. With the default parallel dispatch those lines can interleave across concurrent calls — visually noisy, but not a correctness bug. Fix options if users complain: buffer per-call output and flush in input order after dispatch, force sequential under `-vv`, or prefix each debug line with the `tool_call_id`.

---

## Phase C — Persistent logs + programmatic agents (bindings)

**`ulid` on wasm32 forces target-gating the whole `logs` module.** `llm-store` needs to build for wasm32 so `llm-wasm` can import the `ConversationStore` trait. `ulid` transitively pulls `getrandom`, which needs the `js` feature on wasm32 — but `build_response` is the only user and is native-only. Cleanest fix: move `ulid` + `chrono` into `[target.'cfg(not(target_arch = "wasm32"))'.dependencies]` and gate `logs`/`query` modules behind `cfg(not(target_arch = "wasm32"))`. The alternative (enabling `getrandom/js`) would leak a `js-sys` dep into `llm-store` for zero runtime benefit.

**`ConversationSummary` module move.** The summary type lived in `query.rs` (native-only) but `ConversationStore::list_conversations` needs to return it from the wasm32-visible trait. Moved to the new `store.rs` module (wasm-safe) alongside the trait itself. `ConversationSummary` also picked up a `Deserialize` derive so `JsConversationStore` can round-trip it through `serde_wasm_bindgen::from_value`.

**`pyo3` `extension-module` breaks `cargo test`.** llm-python tests that don't cross the pyo3 boundary (e.g. `response_build` pure helpers) need to compile without linking libpython. Fix: make `extension-module` an opt-out feature (`default = ["extension-module"]`, `extension-module = ["pyo3/extension-module"]`) and run unit tests with `--no-default-features`. `maturin develop` keeps the default, so the real extension build is unaffected.

**`pyo3` `#[pyclass]` requires `Sync`.** Dropped `RefCell<Option<String>>` in favor of `Mutex<Option<String>>` for the client/conversation cid tracker. Same for the per-conversation store handle. `RefCell` is fine on wasm32 (single-threaded) but fails the `PyClassSync` assertion on native.

**Auto-log `Response.prompt` = user turn, not chain history.** `reconstruct_messages` is lossy across multi-iteration chains (intermediate assistant reasoning text is dropped). The Python and WASM bindings log one `Response` per top-level `prompt()` / `Conversation.send()` call — the `prompt` field holds just the user turn text and `response` holds the final assistant reply. `tool_calls` / `tool_results` come from `ChainResult.tool_results` directly, not re-derived from messages.

**`Conversation.persist_to` is attach-only.** If the conversation already has messages, `persist_to` errors with `persist_to must be called before first send` rather than backfilling synthetic Responses with no usage/duration data. Users with an existing cid should call `Conversation.load(client, store, cid)` instead.

**WASM `build_response_wasm` parallel to `llm_store::build_response`.** The native helper pulls `ulid` + `chrono`; on wasm32 we use `crypto.randomUUID` via `js_sys::Reflect` and `js_sys::Date::new_0().to_iso_string()` for the RFC 3339 datetime. Same signature, same field layout — kept as a separate function to keep `llm-store` free of any `js-sys` dep.

**`version_flag` integration test must use `env!("CARGO_PKG_VERSION")`.** The Phase 10 close caught a hardcoded `"0.1.0"` substring assertion in `crates/llm-cli/tests/integration.rs::version_flag` that broke the moment `bump-version.sh` ran. Fix is to compare against the test crate's `CARGO_PKG_VERSION` at compile time so the assertion follows the workspace version automatically. Lesson: anything that hardcodes the version string outside the four files `bump-version.sh` rewrites needs the same treatment, or the bump script needs to learn about it.

**Resolve helpers live in `llm-core::agent`, not duplicated.** `resolve_agent_model`/`system`/`retry`/`tools`/`budget` are pure functions in llm-core shared by both `llm-python::run_agent` and `llm-wasm::runAgent`. Tests live in `llm-core/src/agent.rs` and run via the workspace. The unknown-tool error message is byte-identical to the CLI at `llm-cli/src/commands/agent.rs:331-333` — asserted by a unit test so a future refactor can't diverge.
