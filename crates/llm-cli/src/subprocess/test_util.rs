use std::path::{Path, PathBuf};
use std::process::Command;

/// Write an executable script for a test to run.
///
/// A child process does the writing, so this process never holds the script
/// open for writing. If it did, a test forking on another thread could inherit
/// the descriptor, and running the script would fail with "Text file busy".
pub(crate) fn write_script(dir: &Path, name: &str, script: &str) -> PathBuf {
    let path = dir.join(name);
    let status = Command::new("/bin/sh")
        .args(["-c", r#"printf '%s' "$2" > "$1""#, "sh"])
        .arg(&path)
        .arg(script)
        .status()
        .unwrap();
    assert!(status.success(), "failed to write {}", path.display());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    path
}
