//! Error type returned across the Android native synthesis boundary.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

/// Reports a model, I/O, validation, or JNI boundary failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct NativeError(String);

impl NativeError {
    /// Creates one native boundary error with a human-readable message.
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl Display for NativeError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for NativeError {}

#[cfg(target_os = "android")]
impl From<jni::errors::Error> for NativeError {
    fn from(error: jni::errors::Error) -> Self {
        Self::new(error.to_string())
    }
}

impl From<std::io::Error> for NativeError {
    fn from(error: std::io::Error) -> Self {
        Self::new(error.to_string())
    }
}
