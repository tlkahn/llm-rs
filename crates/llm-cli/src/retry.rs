use async_trait::async_trait;
use llm_core::retry::RetryConfig;
use llm_core::stream::ResponseStream;
use llm_core::types::{ModelInfo, Prompt};
use llm_core::{Provider, Result};

/// A provider wrapper that retries transient errors with exponential backoff.
pub struct RetryProvider<'a> {
    inner: &'a dyn Provider,
    config: RetryConfig,
}

impl<'a> RetryProvider<'a> {
    pub fn new(inner: &'a dyn Provider, config: RetryConfig) -> Self {
        Self { inner, config }
    }
}

#[async_trait]
impl Provider for RetryProvider<'_> {
    fn id(&self) -> &str {
        self.inner.id()
    }

    fn models(&self) -> Vec<ModelInfo> {
        self.inner.models()
    }

    fn needs_key(&self) -> Option<&str> {
        self.inner.needs_key()
    }

    fn key_env_var(&self) -> Option<&str> {
        self.inner.key_env_var()
    }

    fn default_attachment_types(&self) -> &'static [&'static str] {
        self.inner.default_attachment_types()
    }

    fn validate(&self, model: &str, prompt: &Prompt) -> Result<()> {
        self.inner.validate(model, prompt)
    }

    async fn execute(
        &self,
        model: &str,
        prompt: &Prompt,
        key: Option<&str>,
        stream: bool,
    ) -> Result<ResponseStream> {
        let resolved = llm_core::resolve_prompt_paths(prompt)?;
        let prompt = resolved.as_ref();
        let mut last_err = None;
        for attempt in 0..=self.config.max_retries {
            match self.inner.execute(model, prompt, key, stream).await {
                Ok(s) => return Ok(s),
                Err(e) if e.is_retryable() && attempt < self.config.max_retries => {
                    let delay = self.config.delay_for_attempt(attempt);
                    eprintln!(
                        "[retry] Attempt {}/{} failed ({}), retrying in {:.1}s...",
                        attempt + 1,
                        self.config.max_retries + 1,
                        e,
                        delay.as_secs_f64()
                    );
                    tokio::time::sleep(delay).await;
                    last_err = Some(e);
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_core::stream::Chunk;
    use llm_core::LlmError;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A mock provider that fails N times then succeeds.
    struct FailThenSucceed {
        fail_count: u32,
        calls: AtomicU32,
        error: LlmError,
    }

    impl FailThenSucceed {
        fn new(fail_count: u32, error: LlmError) -> Self {
            Self {
                fail_count,
                calls: AtomicU32::new(0),
                error,
            }
        }

        fn call_count(&self) -> u32 {
            self.calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl Provider for FailThenSucceed {
        fn id(&self) -> &str {
            "mock"
        }
        fn models(&self) -> Vec<ModelInfo> {
            vec![ModelInfo::new("mock-model")]
        }

        async fn execute(
            &self,
            _model: &str,
            _prompt: &Prompt,
            _key: Option<&str>,
            _stream: bool,
        ) -> Result<ResponseStream> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n < self.fail_count {
                // Recreate the error each time (LlmError is not Clone)
                match &self.error {
                    LlmError::HttpError { status, message } => {
                        Err(LlmError::HttpError {
                            status: *status,
                            message: message.clone(),
                        })
                    }
                    _ => Err(LlmError::Provider("test error".into())),
                }
            } else {
                let chunks = vec![
                    Ok(Chunk::Text("success".into())),
                    Ok(Chunk::Done),
                ];
                Ok(Box::pin(futures::stream::iter(chunks)))
            }
        }
    }

    /// A provider that always fails.
    struct AlwaysFail {
        calls: AtomicU32,
        error: LlmError,
    }

    impl AlwaysFail {
        fn new(error: LlmError) -> Self {
            Self {
                calls: AtomicU32::new(0),
                error,
            }
        }

        fn call_count(&self) -> u32 {
            self.calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl Provider for AlwaysFail {
        fn id(&self) -> &str {
            "mock"
        }
        fn models(&self) -> Vec<ModelInfo> {
            vec![ModelInfo::new("mock-model")]
        }

        async fn execute(
            &self,
            _model: &str,
            _prompt: &Prompt,
            _key: Option<&str>,
            _stream: bool,
        ) -> Result<ResponseStream> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match &self.error {
                LlmError::HttpError { status, message } => {
                    Err(LlmError::HttpError {
                        status: *status,
                        message: message.clone(),
                    })
                }
                _ => Err(LlmError::Provider("permanent error".into())),
            }
        }
    }

    fn no_jitter_config(max_retries: u32) -> RetryConfig {
        RetryConfig {
            max_retries,
            base_delay_ms: 1, // minimal delay for tests
            max_delay_ms: 10,
            jitter: false,
        }
    }

    #[tokio::test]
    async fn delegates_on_success() {
        let inner = FailThenSucceed::new(
            0,
            LlmError::HttpError { status: 429, message: "unused".into() },
        );
        let retry = RetryProvider::new(&inner, no_jitter_config(3));

        let prompt = Prompt::new("test");
        let stream = retry.execute("mock-model", &prompt, None, false).await;
        assert!(stream.is_ok());
        assert_eq!(inner.call_count(), 1);
    }

    #[tokio::test]
    async fn retries_on_retryable_error() {
        let inner = FailThenSucceed::new(
            2,
            LlmError::HttpError { status: 429, message: "rate limited".into() },
        );
        let retry = RetryProvider::new(&inner, no_jitter_config(3));

        let prompt = Prompt::new("test");
        let stream = retry.execute("mock-model", &prompt, None, false).await;
        assert!(stream.is_ok());
        assert_eq!(inner.call_count(), 3); // 2 failures + 1 success
    }

    #[tokio::test]
    async fn gives_up_after_max_retries() {
        let inner = AlwaysFail::new(
            LlmError::HttpError { status: 429, message: "rate limited".into() },
        );
        let retry = RetryProvider::new(&inner, no_jitter_config(2));

        let prompt = Prompt::new("test");
        let result = retry.execute("mock-model", &prompt, None, false).await;
        assert!(result.is_err());
        // 1 original + 2 retries = 3 total calls
        assert_eq!(inner.call_count(), 3);
        if let Err(LlmError::HttpError { status, .. }) = result {
            assert_eq!(status, 429);
        } else {
            panic!("expected HttpError");
        }
    }

    #[tokio::test]
    async fn no_retry_on_permanent_error() {
        let inner = AlwaysFail::new(
            LlmError::HttpError { status: 401, message: "unauthorized".into() },
        );
        let retry = RetryProvider::new(&inner, no_jitter_config(3));

        let prompt = Prompt::new("test");
        let result = retry.execute("mock-model", &prompt, None, false).await;
        assert!(result.is_err());
        assert_eq!(inner.call_count(), 1); // immediate failure, no retries
    }

    #[tokio::test]
    async fn retry_resolves_path_attachments_before_inner_call() {
        use llm_core::types::{Attachment, AttachmentSource};
        use std::sync::atomic::{AtomicU32, Ordering};

        /// Mock that asserts no Path attachments reach it, fails once to test retry.
        struct PathChecker {
            calls: AtomicU32,
        }

        #[async_trait]
        impl Provider for PathChecker {
            fn id(&self) -> &str {
                "mock"
            }
            fn models(&self) -> Vec<ModelInfo> {
                vec![ModelInfo::new("m")]
            }

            async fn execute(
                &self,
                _model: &str,
                prompt: &Prompt,
                _key: Option<&str>,
                _stream: bool,
            ) -> Result<ResponseStream> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                // Assert: no Path sources should reach the inner provider
                for att in &prompt.attachments {
                    assert!(
                        !matches!(att.source, AttachmentSource::Path(_)),
                        "inner provider received unresolved Path attachment on attempt {}",
                        n + 1
                    );
                }
                if n == 0 {
                    Err(LlmError::HttpError {
                        status: 429,
                        message: "rate limited".into(),
                    })
                } else {
                    Ok(Box::pin(futures::stream::iter(vec![
                        Ok(Chunk::Text("ok".into())),
                        Ok(Chunk::Done),
                    ])))
                }
            }
        }

        // Write a temp file
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        std::io::Write::write_all(&mut tmp, b"image bytes").unwrap();
        std::io::Write::flush(&mut tmp).unwrap();

        let prompt = Prompt::new("describe").with_attachments(vec![Attachment {
            mime_type: Some("image/png".into()),
            source: AttachmentSource::Path(tmp.path().to_path_buf()),
        }]);

        let inner = PathChecker {
            calls: AtomicU32::new(0),
        };
        let retry = RetryProvider::new(&inner, no_jitter_config(1));
        let result = retry.execute("m", &prompt, None, false).await;
        assert!(result.is_ok());
        assert_eq!(inner.calls.load(Ordering::SeqCst), 2); // 1 fail + 1 success
    }

    #[test]
    fn preserves_provider_metadata() {
        let inner = FailThenSucceed::new(
            0,
            LlmError::HttpError { status: 429, message: "unused".into() },
        );
        let retry = RetryProvider::new(&inner, RetryConfig::default());

        assert_eq!(retry.id(), "mock");
        assert_eq!(retry.models().len(), 1);
        assert_eq!(retry.needs_key(), None);
        assert_eq!(retry.key_env_var(), None);
    }

    /// A provider whose `validate` rejects every prompt.
    struct RejectAll;

    #[async_trait]
    impl Provider for RejectAll {
        fn id(&self) -> &str {
            "mock"
        }
        fn models(&self) -> Vec<ModelInfo> {
            vec![]
        }
        fn validate(&self, model: &str, _prompt: &Prompt) -> Result<()> {
            Err(LlmError::Config(format!("{model} rejected")))
        }
        async fn execute(
            &self,
            _model: &str,
            _prompt: &Prompt,
            _key: Option<&str>,
            _stream: bool,
        ) -> Result<ResponseStream> {
            unreachable!("validate only")
        }
    }

    #[test]
    fn retry_provider_forwards_validate() {
        let retry = RetryProvider::new(&RejectAll, no_jitter_config(3));
        let result = retry.validate("some-model", &Prompt::new("test"));
        assert_eq!(
            result.err().map(|e| e.to_string()).as_deref(),
            Some("config error: some-model rejected")
        );
    }

    #[cfg(feature = "openai")]
    #[test]
    fn retry_provider_forwards_default_attachment_types() {
        let inner = llm_openai::provider::OpenAiProvider::new("http://unused");
        let retry = RetryProvider::new(&inner, RetryConfig::default());

        assert_eq!(
            retry.default_attachment_types(),
            inner.default_attachment_types()
        );
        assert_eq!(
            retry.default_attachment_types(),
            llm_core::types::DEFAULT_IMAGE_MIME_TYPES
        );
    }
}
