//! Exposes multi-voice `RuneVox` v8 (`44.1 kHz`) synthesis through a focused Android JNI boundary
//! backed by host-testable safe Rust core modules.

#![deny(unsafe_code)]

#[cfg(target_os = "android")]
#[allow(unsafe_code)]
mod android;
#[cfg(any(target_os = "android", all(unix, test)))]
mod chunker;
#[cfg(any(target_os = "android", all(unix, test)))]
mod engine;
#[cfg(any(target_os = "android", all(unix, test)))]
mod error;
#[cfg(any(target_os = "android", all(unix, test)))]
mod handles;
#[cfg(any(target_os = "android", test))]
mod pcm;
#[cfg(any(target_os = "android", all(unix, test)))]
#[allow(unsafe_code)]
mod resource;
#[cfg(all(unix, test))]
#[path = "../../test_assets.rs"]
mod test_assets;
#[cfg(any(target_os = "android", all(unix, test)))]
mod utf16;
