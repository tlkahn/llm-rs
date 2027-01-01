#![cfg(feature = "openai")]

use assert_cmd::Command;
use predicates::prelude::*;
use std::fs;
use tempfile::TempDir;
use wiremock::MockServer;

fn cli(dir: &TempDir) -> Command {
    let mut cmd = Command::cargo_bin("llm").unwrap();
    cmd.env("LLM_USER_PATH", dir.path())
        .env_remove("OPENAI_BASE_URL")
        .env_remove("OPENAI_API_KEY")
        .env_remove("ANTHROPIC_API_KEY");
    cmd
}

fn fixture() -> TempDir {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("models-openai.json"),
        r#"{
        "fetched_at":"2026-06-01T00:00:00Z",
        "models":{"gpt-4o":null,"gpt-new":"2030-01-15","gpt-image-1":null}
    }"#,
    )
    .unwrap();
    dir
}

#[test]
fn list_and_lookup_use_the_cache_offline() {
    let dir = fixture();
    cli(&dir)
        .args(["models", "list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("gpt-4o (openai)").count(1))
        .stdout(predicate::str::contains("gpt-new (openai)"))
        .stdout(predicate::str::contains("gpt-image-1").not());
    fs::create_dir(dir.path().join("agents")).unwrap();
    fs::write(dir.path().join("agents/demo.toml"), "model = \"gpt-new\"\n").unwrap();
    cli(&dir)
        .args(["agent", "run", "demo", "--dry-run", "hello"])
        .assert()
        .success()
        .stderr(predicate::str::contains("2030-01-15"));
}

#[test]
fn invalid_cache_falls_back_to_builtins_and_unknown_ids_suggest_refresh() {
    let dir = fixture();
    fs::write(dir.path().join("models-openai.json"), "{").unwrap();
    cli(&dir)
        .args(["models", "list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("gpt-4o (openai)"));
    cli(&dir)
        .args(["-m", "gpt-new", "hi"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("llm models refresh"));
}

#[tokio::test]
async fn custom_host_neither_receives_a_key_nor_inherits_official_models() {
    let dir = fixture();
    let server = MockServer::start().await;
    cli(&dir)
        .env("OPENAI_BASE_URL", server.uri())
        .env("OPENAI_API_KEY", "example")
        .args(["models", "refresh"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("skipped custom endpoint"));
    cli(&dir)
        .env("OPENAI_BASE_URL", server.uri())
        .args(["models", "list"])
        .assert()
        .success()
        .stdout(predicate::str::contains("gpt-new").not());
    assert!(server.received_requests().await.unwrap().is_empty());
}
