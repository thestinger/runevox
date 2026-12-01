//! Defines `RuneVox`'s deterministic native model archive and frontend schemas.

#![forbid(unsafe_code)]

mod archive;
mod checksum;
pub mod g2p;
pub mod text_frontend;

pub use archive::{
    Archive, ArchivedTensor, DataType, FormatError, ModelKind, TensorInput, TensorLayout, encode,
};
