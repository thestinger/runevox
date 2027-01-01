//! Release assets shared by the voice and Android host tests.

use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) struct V8Assets {
    pub(crate) base: PathBuf,
    pub(crate) lexicon: PathBuf,
    pub(crate) g2p: PathBuf,
    pub(crate) voice_a: PathBuf,
    pub(crate) voice_b: PathBuf,
    pub(crate) voices: Vec<PathBuf>,
}

pub(crate) fn v8_assets() -> V8Assets {
    let dir = std::env::var_os("RUNEVOX_V8_TEST_DIR")
        .filter(|value| !value.is_empty())
        .expect("set RUNEVOX_V8_TEST_DIR to the Android model asset directory");
    // Cargo runs each test from its package directory. Resolve relative paths from the workspace.
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = workspace.join(dir);
    let mut voices: Vec<_> = std::fs::read_dir(dir.join("voices"))
        .unwrap_or_else(|e| panic!("cannot read voices in {}: {e}", dir.display()))
        .map(|entry| entry.expect("read voice entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "rvvoice"))
        .collect();
    voices.sort();
    let assets = V8Assets {
        base: dir.join("base-en-44k.runevox"),
        lexicon: dir.join("lexicon.bin"),
        g2p: dir.join("g2p.tensors"),
        voice_a: dir.join("voices/hifi_6097.rvvoice"),
        voice_b: dir.join("voices/hifi_92.rvvoice"),
        voices,
    };
    for path in [
        &assets.base,
        &assets.lexicon,
        &assets.g2p,
        &assets.voice_a,
        &assets.voice_b,
    ] {
        assert!(
            path.is_file(),
            "missing required v8 test asset: {}",
            path.display()
        );
    }

    // Trust the release pins in this checkout, even if the supplied folder has its own manifest.
    let check = Command::new("sha256sum")
        .current_dir(&dir)
        .args(["--check", "--strict", "--quiet"])
        .arg(workspace.join("crates/v8-models.sha256"))
        .output()
        .unwrap_or_else(|e| panic!("cannot run sha256sum in {}: {e}", dir.display()));
    assert!(
        check.status.success(),
        "v8 assets in {} failed verification:\n{}{}",
        dir.display(),
        String::from_utf8_lossy(&check.stdout),
        String::from_utf8_lossy(&check.stderr),
    );
    assert_eq!(assets.voices.len(), 19, "unexpected v8 voice roster");
    assets
}
