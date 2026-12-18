pub mod agent;
pub mod attachment;
pub mod chain;
pub mod config;
pub mod error;
pub mod provider;
pub mod retry;
pub mod schema;
pub mod stream;
pub mod tools;
pub mod types;

// Re-export key types at crate root for convenience
pub use agent::{
    AgentConfig, AgentInfo, AgentSource, BudgetConfig, discover_agents, resolve_agent,
    resolve_agent_budget, resolve_agent_model, resolve_agent_retry, resolve_agent_system,
    resolve_agent_tools,
};
pub use attachment::{ResolvedAttachment, ResolvedImageBlock, resolve_attachments, resolve_prompt_paths, resolve_to_base64};
pub use chain::{ChainError, ChainEvent, ChainResult, MissingAnswer, ParallelConfig, ToolExecutor, chain};
pub use config::{Config, KeyStore, Paths, parse_option_value, resolve_key};
pub use error::{LlmError, Result};
pub use retry::RetryConfig;
pub use provider::Provider;
pub use schema::{close_schema, multi_schema, parse_schema_dsl};
pub use stream::{
    Chunk, ResponseStream, StopReason, collect_stop_reason, collect_text, collect_tool_calls,
    collect_usage,
};
pub use tools::BuiltinToolRegistry;
pub use types::{
    Attachment, AttachmentSource, DEFAULT_IMAGE_MIME_TYPES, Message, ModelInfo, Options, Prompt,
    Response, Role, Tool, ToolCall, ToolResult, Usage, max_tokens_option,
};
