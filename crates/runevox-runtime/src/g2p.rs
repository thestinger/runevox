//! Executes the arbitrary-length Inkling 2 Mini `PonderNet` English G2P v2 model.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use runevox_model::{Archive, g2p};

use crate::g2p_v2::{Inkling2Model, WorkspaceV2};

/// Owns the native English grapheme-to-phoneme v2 model (arbitrary-length Inkling 2 Mini).
pub struct GraphemeToPhoneme {
    model: Box<Inkling2Model>,
    workspace: Box<WorkspaceV2>,
    #[cfg(test)]
    invocations: usize,
}

impl GraphemeToPhoneme {
    /// Loads and validates one G2P v2 archive.
    ///
    /// # Errors
    ///
    /// Returns an error when the archive or fixed model schema is invalid.
    pub fn from_bytes(encoded: &[u8]) -> Result<Self, G2pError> {
        let archive = Archive::parse(encoded).map_err(G2pError::from_error)?;
        g2p::validate_archive(&archive).map_err(G2pError::from_error)?;
        let model = Box::new(Inkling2Model::from_archive(&archive)?);
        let workspace = Box::new(WorkspaceV2::new());
        Ok(Self {
            model,
            workspace,
            #[cfg(test)]
            invocations: 0,
        })
    }

    #[cfg(test)]
    pub(crate) fn invocations(&self) -> usize {
        self.invocations
    }

    /// Predicts folded IPA token IDs for one direct network invocation (`1..=64` ASCII letters/apostrophes).
    ///
    /// # Errors
    ///
    /// Returns an error when the input violates the direct invocation boundary.
    pub fn predict_ids(&mut self, graphemes: &str) -> Result<Vec<u8>, G2pError> {
        self.model.predict_ids(graphemes, &mut self.workspace)
    }

    /// Converts arbitrary UTF-8 token text into accepted phoneme characters.
    ///
    /// Executes up to 64 graphemes in one arbitrary-length pass (chunking longer strings cleanly).
    ///
    /// # Errors
    ///
    /// Never fails for valid UTF-8; retains `Result` for caller ergonomics.
    pub fn phonemize(&mut self, graphemes: &str) -> Result<String, G2pError> {
        if graphemes.is_empty() {
            return Ok(String::new());
        }
        #[cfg(test)]
        {
            self.invocations += 1;
        }
        Ok(self.model.phonemize(graphemes, &mut self.workspace))
    }
}

/// Reports an invalid G2P archive, input, or model output.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct G2pError(String);

impl G2pError {
    /// Creates one G2P error.
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// Wraps one lower-level model error.
    pub(crate) fn from_error(error: impl Display) -> Self {
        Self::new(error.to_string())
    }
}

impl Display for G2pError {
    /// Formats the G2P error.
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for G2pError {}

#[cfg(test)]
pub(crate) mod tests {
    //! Verifies G2P v2 archive validation and arbitrary-length graph execution.

    use runevox_model::g2p;
    use runevox_model::{DataType, ModelKind, TensorInput, TensorLayout, encode};

    use super::GraphemeToPhoneme;

    /// Loads a synthetic G2P v2 archive (INT8 + FP16 + FP32) and runs arbitrary-length inference.
    #[test]
    fn v2_fixture_loads_and_handles_long_words() {
        let encoded = v2_fixture(1);
        let mut model = GraphemeToPhoneme::from_bytes(&encoded).expect("v2 fixture must load");

        assert!(model.predict_ids("").is_err());
        assert!(model.predict_ids("c@at").is_err());
        assert!(model.predict_ids(&"a".repeat(65)).is_err());

        let long_word = "pseudohypoparathyroidism";
        let ids = model.predict_ids(long_word).expect("24-char direct pass");
        assert_ne!(ids, []);
        let ipa = model.phonemize(long_word).expect("24-char phonemize");
        assert_ne!(ipa, "");

        let max_word = "a".repeat(64);
        assert!(model.predict_ids(&max_word).is_ok());
        // Strings longer than 64 chars safely chunk in phonemize without failing.
        assert!(model.phonemize(&"a".repeat(80)).is_ok());
    }

    /// Rejects malformed G2P v2 archives (invalid halt threshold, overflowing Int8 scale).
    #[test]
    fn v2_rejects_invalid_threshold_and_overflowing_scale() {
        let bad = v2_fixture_inner(0.0, Some(1), 0.01);
        assert!(GraphemeToPhoneme::from_bytes(&bad).is_err());
        let bad_hi = v2_fixture_inner(1.5, Some(1), 0.01);
        assert!(GraphemeToPhoneme::from_bytes(&bad_hi).is_err());
        let bad_scale = v2_fixture_inner(0.5, Some(1), f32::MAX);
        assert!(GraphemeToPhoneme::from_bytes(&bad_scale).is_err());
    }

    /// Builds a finite synthetic G2P v2 archive that emits `emit_id` (`1..=74`) cleanly.
    pub(crate) fn v2_fixture(emit_id: usize) -> Vec<u8> {
        v2_fixture_inner(0.5, Some(emit_id), 0.01)
    }

    /// Builds a finite synthetic G2P v2 archive whose output bias always selects blank (`""`).
    pub(crate) fn v2_blank_fixture() -> Vec<u8> {
        v2_fixture_inner(0.5, None, 0.01)
    }

    #[allow(clippy::too_many_lines)]
    fn v2_fixture_inner(threshold: f32, emit_id: Option<usize>, int8_scale: f32) -> Vec<u8> {
        let mut raw: Vec<(String, DataType, Vec<u64>, Vec<u8>)> = Vec::new();
        for spec in g2p::v2_tensor_specs() {
            let elems: usize = spec
                .dimensions()
                .iter()
                .try_fold(1_usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
                .expect("v2 fixture size fits usize");
            if spec.name() == "halt_threshold" {
                raw.push((
                    spec.name().to_owned(),
                    DataType::Float32,
                    spec.dimensions().to_vec(),
                    threshold.to_le_bytes().to_vec(),
                ));
            } else if spec.name() == "halt_step_bias" {
                let mut bytes = vec![0_u8; elems * size_of::<f32>()];
                if emit_id.is_none() {
                    bytes[0..4].copy_from_slice(&10.0_f32.to_le_bytes());
                }
                raw.push((
                    spec.name().to_owned(),
                    DataType::Float32,
                    spec.dimensions().to_vec(),
                    bytes,
                ));
            } else if spec.name() == "p1_emb.weight" {
                let mut bytes = vec![0_u8; elems * size_of::<f32>()];
                if emit_id.is_some() {
                    let bos_off = g2p::V2_TGT_VOCAB_SIZE * g2p::V2_MODEL_CHANNELS;
                    bytes[bos_off * 4..(bos_off + 1) * 4].copy_from_slice(&1.0_f32.to_le_bytes());
                }
                raw.push((
                    spec.name().to_owned(),
                    DataType::Float32,
                    spec.dimensions().to_vec(),
                    bytes,
                ));
            } else if spec.name() == "joint_out.weight" {
                let mut bytes = vec![0_u8; elems * size_of::<f32>()];
                if let Some(eid) = emit_id {
                    let d = g2p::V2_MODEL_CHANNELS;
                    bytes[0..4].copy_from_slice(&(-6.0_f32).to_le_bytes());
                    bytes[(eid * d) * 4..(eid * d + 1) * 4]
                        .copy_from_slice(&6.0_f32.to_le_bytes());
                }
                raw.push((
                    spec.name().to_owned(),
                    DataType::Float32,
                    spec.dimensions().to_vec(),
                    bytes,
                ));
            } else if spec.name() == "joint_out.bias" {
                let mut bytes = vec![0_u8; elems * size_of::<f32>()];
                bytes[0..4].copy_from_slice(&4.0_f32.to_le_bytes());
                raw.push((
                    spec.name().to_owned(),
                    DataType::Float32,
                    spec.dimensions().to_vec(),
                    bytes,
                ));
            } else if spec.dimensions().len() >= 2
                && !spec.name().contains("emb")
                && !spec.name().contains("joint_out")
                && !spec.name().contains("out_proj")
            {
                let rows = usize::try_from(spec.dimensions()[0]).expect("rows fit usize");
                raw.push((
                    spec.name().to_owned(),
                    DataType::Int8,
                    spec.dimensions().to_vec(),
                    vec![0_u8; elems],
                ));
                let mut scales = Vec::with_capacity(rows * 4);
                for _ in 0..rows {
                    scales.extend_from_slice(&int8_scale.to_le_bytes());
                }
                raw.push((
                    format!("{}.scale", spec.name()),
                    DataType::Float32,
                    vec![spec.dimensions()[0]],
                    scales,
                ));
            } else {
                raw.push((
                    spec.name().to_owned(),
                    DataType::Float16,
                    spec.dimensions().to_vec(),
                    vec![0_u8; elems * 2],
                ));
            }
        }
        let inputs: Vec<TensorInput<'_>> = raw
            .iter()
            .map(|(n, dt, d, b)| TensorInput::new(n, *dt, TensorLayout::RowMajor, d, b))
            .collect();
        encode(
            ModelKind::GraphemeToPhoneme,
            g2p::SCHEMA_VERSION_V2,
            &inputs,
        )
        .expect("v2 fixture archive must encode")
    }
}
