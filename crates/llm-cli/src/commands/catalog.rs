//! Explicit discovery for the CLI. Listing and lookup only read local data.
use std::collections::{BTreeMap, HashSet};
use std::time::Duration;

use chrono::{DateTime, NaiveDate, Utc};
use llm_core::{KeyStore, LlmError, ModelInfo, Paths, Provider, Result, resolve_key};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Default)]
pub(super) struct Catalog {
    fetched_at: DateTime<Utc>,
    models: BTreeMap<String, Option<NaiveDate>>,
}

impl Catalog {
    pub(super) fn shutdown(&self, id: &str) -> Option<NaiveDate> {
        self.models.get(id).copied().flatten()
    }

    pub(super) fn models(&self, provider: &dyn Provider) -> Vec<ModelInfo> {
        let mut models = provider.models();
        let builtins = models.len();
        for id in self.models.keys() {
            if !models[..builtins].iter().any(|m| m.id == *id) {
                models.push(ModelInfo::new(id));
            }
        }
        models
    }
}

// Never use a native provider key to probe a gateway. Keep custom endpoints
// out of both discovery and cache lookup, even when the API shape matches.
fn official(id: &str) -> Option<&'static str> {
    let (variable, origin) = match id {
        "openai" if cfg!(feature = "openai") => ("OPENAI_BASE_URL", "https://api.openai.com"),
        "anthropic" if cfg!(feature = "anthropic") => {
            ("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
        }
        _ => return None,
    };
    match std::env::var(variable) {
        Err(std::env::VarError::NotPresent) => Some(origin),
        Ok(url) if url.trim_end_matches('/') == origin => Some(origin),
        _ => None,
    }
}

fn chat_model(provider: &str, id: &str) -> bool {
    if id.is_empty() || id.len() > 256 || !id.bytes().all(|b| b.is_ascii_graphic()) {
        return false;
    }
    match provider {
        "openai" => {
            let family = id
                .strip_prefix("ft:")
                .unwrap_or(id)
                .split(':')
                .next()
                .unwrap_or_default();
            (family.starts_with("gpt-")
                || family.starts_with("chatgpt-")
                || family.starts_with('o')
                    && family.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
                && ![
                    "image",
                    "audio",
                    "tts",
                    "realtime",
                    "transcribe",
                    "embedding",
                    "moderation",
                    "codex",
                    "deep-research",
                ]
                .iter()
                .any(|part| family.contains(part))
        }
        "anthropic" => id.starts_with("claude-"),
        _ => false,
    }
}

fn cache_path(paths: &Paths, provider: &str) -> std::path::PathBuf {
    paths.data_dir().join(format!("models-{provider}.json"))
}

pub(super) fn load(paths: &Paths, provider: &str) -> Catalog {
    if official(provider).is_none() {
        return Catalog::default();
    }
    let mut catalog: Catalog = std::fs::File::open(cache_path(paths, provider))
        .ok()
        .and_then(|file| serde_json::from_reader(file).ok())
        .unwrap_or_default();
    catalog.models.retain(|id, _| chat_model(provider, id));
    catalog
}

#[derive(Deserialize)]
struct Page {
    data: Vec<Entry>,
    #[serde(default)]
    has_more: bool,
    last_id: Option<String>,
}

#[derive(Deserialize)]
struct Entry {
    id: String,
    shutdown_date: Option<NaiveDate>,
}

async fn fetch(provider: &str, origin: &str, key: &str) -> std::result::Result<Catalog, String> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|_| "could not initialize HTTP client")?;
    let mut models = BTreeMap::new();
    let mut seen = HashSet::new();
    let mut cursor: Option<String> = None;
    for _ in 0..100 {
        let request = client.get(format!("{origin}/v1/models"));
        let (mut request, param) = match provider {
            "openai" => (request.bearer_auth(key), "after"),
            "anthropic" => (
                request
                    .header("x-api-key", key)
                    .header("anthropic-version", "2023-06-01"),
                "after_id",
            ),
            _ => return Err("unsupported provider".into()),
        };
        if let Some(value) = &cursor {
            request = request.query(&[(param, value)]);
        }
        let response = request.send().await.map_err(|_| "request failed")?;
        if !response.status().is_success() {
            return Err(format!("HTTP {}", response.status()));
        }
        let page: Page = response.json().await.map_err(|_| "invalid model list")?;
        for item in page.data {
            if chat_model(provider, &item.id) {
                models.insert(item.id, item.shutdown_date);
            }
        }
        if !page.has_more {
            if models.is_empty() {
                return Err("no recognized chat models".into());
            }
            return Ok(Catalog {
                fetched_at: Utc::now(),
                models,
            });
        }
        let next = page
            .last_id
            .filter(|id| !id.is_empty() && seen.insert(id.clone()))
            .ok_or("missing or repeated page cursor")?;
        cursor = Some(next);
    }
    Err("too many pages".into())
}

fn save(paths: &Paths, provider: &str, catalog: &Catalog) -> Result<()> {
    std::fs::create_dir_all(paths.data_dir())?;
    let mut file = tempfile::NamedTempFile::new_in(paths.data_dir())?;
    serde_json::to_writer(&mut file, catalog).map_err(std::io::Error::other)?;
    file.persist(cache_path(paths, provider))
        .map_err(|e| e.error)?;
    Ok(())
}

pub(super) async fn refresh(paths: &Paths) -> Result<()> {
    refresh_with(paths, official).await
}

async fn refresh_with<'a>(
    paths: &Paths,
    origin_for: impl Fn(&str) -> Option<&'a str>,
) -> Result<()> {
    let keys = KeyStore::load(&paths.keys_file())?;
    let mut updated = false;
    for provider in super::compiled_providers() {
        let id = provider.id();
        let Some(origin) = origin_for(id) else {
            eprintln!("{id}: skipped custom endpoint");
            continue;
        };
        let Ok(key) = resolve_key(None, &keys, id, provider.key_env_var()) else {
            eprintln!("{id}: no key configured");
            continue;
        };
        let result = fetch(id, origin, &key).await.and_then(|catalog| {
            save(paths, id, &catalog).map_err(|e| e.to_string())?;
            Ok(catalog.models.len())
        });
        match result {
            Ok(count) => {
                println!("{id}: refreshed {count} models");
                updated = true;
            }
            Err(reason) => eprintln!("{id}: {reason}; previous cache unchanged"),
        }
    }
    if !updated {
        return Err(LlmError::Config("no model lists refreshed".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wiremock::matchers::{method, path, query_param, query_param_is_missing};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn follows_each_providers_cursor_and_keeps_keys_separate() {
        for (id, param, model) in [
            ("openai", "after", "gpt-future"),
            ("anthropic", "after_id", "claude-future"),
        ] {
            let server = MockServer::start().await;
            Mock::given(method("GET")).and(path("/v1/models"))
                .and(query_param_is_missing(param))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "data": [{"id":"gpt-image-1"},{"id":"gpt-4o-mini-transcribe"},{"id":"text-embedding-3-large"}],
                    "has_more": true, "last_id": "page-1"
                }))).expect(1).mount(&server).await;
            Mock::given(method("GET"))
                .and(path("/v1/models"))
                .and(query_param(param, "page-1"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "data": [{"id":model, "shutdown_date":"2030-01-15"}]
                })))
                .expect(1)
                .mount(&server)
                .await;
            let catalog = fetch(id, &server.uri(), "example").await.unwrap();
            assert_eq!(catalog.models.len(), 1);
            assert_eq!(catalog.shutdown(model).unwrap().to_string(), "2030-01-15");
            for request in server.received_requests().await.unwrap() {
                if id == "openai" {
                    assert_eq!(request.headers["authorization"], "Bearer example");
                    assert!(!request.headers.contains_key("x-api-key"));
                } else {
                    assert_eq!(request.headers["x-api-key"], "example");
                    assert_eq!(request.headers["anthropic-version"], "2023-06-01");
                    assert!(!request.headers.contains_key("authorization"));
                }
            }
        }
    }

    #[tokio::test]
    async fn refuses_redirects_and_incomplete_or_repeated_pages() {
        let other = MockServer::start().await;
        for response in [
            ResponseTemplate::new(307).insert_header("location", other.uri()),
            ResponseTemplate::new(200)
                .set_body_json(json!({"data":[{"id":"gpt-partial"}],"has_more":true})),
            ResponseTemplate::new(200).set_body_json(
                json!({"data":[{"id":"gpt-partial"}],"has_more":true,"last_id":"same"}),
            ),
            ResponseTemplate::new(401).set_body_string("sensitive server diagnostic"),
        ] {
            let server = MockServer::start().await;
            Mock::given(method("GET"))
                .respond_with(response)
                .mount(&server)
                .await;
            let Err(error) = fetch("openai", &server.uri(), "example").await else {
                panic!("expected failure")
            };
            assert!(!error.contains("sensitive"));
            assert!(server.received_requests().await.unwrap().len() <= 2);
        }
        assert!(other.received_requests().await.unwrap().is_empty());
    }

    #[cfg(all(feature = "openai", feature = "anthropic"))]
    #[tokio::test]
    async fn one_failed_refresh_keeps_its_previous_cache_and_updates_the_other() {
        let dir = tempfile::tempdir().unwrap();
        let paths = Paths::from_dir(dir.path());
        let mut keys = KeyStore::load(&paths.keys_file()).unwrap();
        keys.set("openai", "first").unwrap();
        keys.set("anthropic", "second").unwrap();
        let first = MockServer::start().await;
        let second = MockServer::start().await;
        let old = Catalog {
            fetched_at: Utc::now(),
            models: BTreeMap::from([("gpt-old".into(), None)]),
        };
        save(&paths, "openai", &old).unwrap();
        let before = std::fs::read(cache_path(&paths, "openai")).unwrap();
        Mock::given(wiremock::matchers::header("authorization", "Bearer first"))
            .respond_with(ResponseTemplate::new(503))
            .expect(1)
            .mount(&first)
            .await;
        Mock::given(wiremock::matchers::header("x-api-key", "second"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"data":[{"id":"claude-new"}]})),
            )
            .expect(1)
            .mount(&second)
            .await;
        let (a, b) = (first.uri(), second.uri());
        refresh_with(&paths, |id| match id {
            "openai" => Some(&a),
            "anthropic" => Some(&b),
            _ => None,
        })
        .await
        .unwrap();
        assert_eq!(std::fs::read(cache_path(&paths, "openai")).unwrap(), before);
        let saved = std::fs::read_to_string(cache_path(&paths, "anthropic")).unwrap();
        assert!(saved.contains("claude-new"));
        assert!(!saved.contains("second"));
    }

    #[test]
    fn saves_and_replaces_only_the_target_catalog() {
        let dir = tempfile::tempdir().unwrap();
        let paths = Paths::from_dir(dir.path());
        let mut catalog = Catalog {
            fetched_at: Utc::now(),
            models: BTreeMap::new(),
        };
        catalog.models.insert("gpt-new".into(), None);
        save(&paths, "openai", &catalog).unwrap();
        catalog.models.insert("gpt-next".into(), None);
        save(&paths, "openai", &catalog).unwrap();
        let stored: Catalog =
            serde_json::from_reader(std::fs::File::open(cache_path(&paths, "openai")).unwrap())
                .unwrap();
        assert_eq!(stored.fetched_at, catalog.fetched_at);
        assert_eq!(stored.models, catalog.models);
        assert!(!cache_path(&paths, "anthropic").exists());
    }
}
