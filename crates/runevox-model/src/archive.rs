//! Encodes and validates the canonical `.runevox` tensor archive.

use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::str;

use crate::checksum::xxh64;

const MAGIC: [u8; 8] = *b"RUNEVOX\0";
const FORMAT_VERSION: u16 = 2;
const HEADER_SIZE: usize = 64;
const RECORD_SIZE: usize = 96;
const MAX_RANK: usize = 4;
const MAX_TENSORS: usize = 4_096;
const MAX_NAME_BYTES: usize = 256;
const ALIGNMENT: usize = 64;
const CHECKSUM_OFFSET: usize = 56;

/// Identifies the fixed `RuneVox` component stored in an archive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum ModelKind {
    /// Stores the text encoder and duration predictor.
    TextDuration = 1,
    /// Stores the flow condition projection.
    Conditioner = 2,
    /// Stores the fixed one-step latent flow.
    Flow = 3,
    /// Stores the streaming latent-iSTFT renderer.
    Renderer = 4,
    /// Stores trainable weights and optimizer state.
    TrainingCheckpoint = 5,
    /// Stores exact phone timing and renderer latents for training.
    TrainingShard = 6,
    /// Stores tokenizer, part-of-speech, and pronunciation resources.
    TextFrontend = 7,
    /// Stores an English grapheme-to-phoneme model.
    GraphemeToPhoneme = 8,
    /// Stores the waveform-to-latent analysis encoder.
    AnalysisEncoder = 9,
    /// Stores an unquantized frozen flow teacher for training.
    FlowTeacher = 10,
    /// Stores the task-specific contextual pronunciation selector.
    ContextualG2pSelector = 11,
    /// Stores a frozen contextual text-to-acoustic alignment model.
    ContextualAlignment = 12,
    /// Stores exact corpus-ordered alignment durations for training resume.
    AlignmentDurations = 13,
    /// Stores named inference weights without optimizer history.
    InferenceWeights = 14,
}

impl ModelKind {
    /// Decodes one on-disk model-kind tag.
    fn from_code(code: u16) -> Result<Self, FormatError> {
        match code {
            1 => Ok(Self::TextDuration),
            2 => Ok(Self::Conditioner),
            3 => Ok(Self::Flow),
            4 => Ok(Self::Renderer),
            5 => Ok(Self::TrainingCheckpoint),
            6 => Ok(Self::TrainingShard),
            7 => Ok(Self::TextFrontend),
            8 => Ok(Self::GraphemeToPhoneme),
            9 => Ok(Self::AnalysisEncoder),
            10 => Ok(Self::FlowTeacher),
            11 => Ok(Self::ContextualG2pSelector),
            12 => Ok(Self::ContextualAlignment),
            13 => Ok(Self::AlignmentDurations),
            14 => Ok(Self::InferenceWeights),
            _ => Err(FormatError::new(format!("unknown model kind {code}"))),
        }
    }

    /// Returns the stable on-disk model-kind tag.
    const fn code(self) -> u16 {
        self as u16
    }
}

/// Identifies a tensor's encoded scalar representation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum DataType {
    /// Stores IEEE 754 binary32 values.
    Float32 = 1,
    /// Stores IEEE 754 binary16 values.
    Float16 = 2,
    /// Stores bfloat16 values.
    BFloat16 = 3,
    /// Stores signed eight-bit integers.
    Int8 = 4,
    /// Stores unsigned eight-bit integers.
    UInt8 = 5,
    /// Stores signed little-endian 32-bit integers.
    Int32 = 6,
    /// Stores two signed two's-complement four-bit values per byte.
    PackedInt4 = 7,
    /// Stores IEEE 754 binary64 values.
    Float64 = 8,
}

impl DataType {
    /// Decodes one on-disk data-type tag.
    fn from_code(code: u16) -> Result<Self, FormatError> {
        match code {
            1 => Ok(Self::Float32),
            2 => Ok(Self::Float16),
            3 => Ok(Self::BFloat16),
            4 => Ok(Self::Int8),
            5 => Ok(Self::UInt8),
            6 => Ok(Self::Int32),
            7 => Ok(Self::PackedInt4),
            8 => Ok(Self::Float64),
            _ => Err(FormatError::new(format!("unknown tensor data type {code}"))),
        }
    }

    /// Returns the stable on-disk data-type tag.
    const fn code(self) -> u16 {
        self as u16
    }

    /// Returns the required encoded bytes for an element count.
    fn encoded_bytes(self, elements: u64) -> Result<u64, FormatError> {
        if self == Self::PackedInt4 {
            return elements
                .checked_add(1)
                .map(|rounded| rounded / 2)
                .ok_or_else(|| FormatError::new("packed INT4 byte count overflows u64"));
        }
        let width = match self {
            Self::Float32 | Self::Int32 => 4,
            Self::Float16 | Self::BFloat16 => 2,
            Self::Int8 | Self::UInt8 => 1,
            Self::Float64 => 8,
            Self::PackedInt4 => unreachable!("packed INT4 returned above"),
        };
        elements
            .checked_mul(width)
            .ok_or_else(|| FormatError::new("tensor byte count overflows u64"))
    }
}

/// Describes how logical tensor elements are ordered in the payload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum TensorLayout {
    /// Stores the final dimension contiguously.
    RowMajor = 1,
    /// Packs pairs of output channels, then traverses input channels.
    InputMajorOutputPair = 2,
    /// Packs groups of eight outputs, then traverses input channels.
    OutputChannelTile8 = 3,
    /// Packs eight-input tiles for pairs of signed INT8 output channels.
    InputTile8OutputPair = 4,
    /// Packs eight-input tiles within contiguous eight-output dot-product tiles.
    InputTile8OutputTile8 = 5,
}

impl TensorLayout {
    /// Decodes one on-disk layout tag.
    fn from_code(code: u16) -> Result<Self, FormatError> {
        match code {
            1 => Ok(Self::RowMajor),
            2 => Ok(Self::InputMajorOutputPair),
            3 => Ok(Self::OutputChannelTile8),
            4 => Ok(Self::InputTile8OutputPair),
            5 => Ok(Self::InputTile8OutputTile8),
            _ => Err(FormatError::new(format!("unknown tensor layout {code}"))),
        }
    }

    /// Returns the stable on-disk layout tag.
    const fn code(self) -> u16 {
        self as u16
    }
}

/// Borrows one tensor supplied to [`encode`].
#[derive(Clone, Copy, Debug)]
pub struct TensorInput<'data> {
    name: &'data str,
    data_type: DataType,
    layout: TensorLayout,
    dimensions: &'data [u64],
    data: &'data [u8],
}

impl<'data> TensorInput<'data> {
    /// Creates one borrowed tensor description.
    #[must_use]
    pub const fn new(
        name: &'data str,
        data_type: DataType,
        layout: TensorLayout,
        dimensions: &'data [u64],
        data: &'data [u8],
    ) -> Self {
        Self {
            name,
            data_type,
            layout,
            dimensions,
            data,
        }
    }
}

/// Exposes one fully validated tensor without copying its payload.
#[derive(Clone, Debug)]
pub struct ArchivedTensor<'archive> {
    name: &'archive str,
    data_type: DataType,
    layout: TensorLayout,
    dimensions: [u64; MAX_RANK],
    rank: usize,
    elements: u64,
    data_offset: usize,
    data: &'archive [u8],
}

impl ArchivedTensor<'_> {
    /// Returns the canonical tensor name.
    #[must_use]
    pub const fn name(&self) -> &str {
        self.name
    }

    /// Returns the encoded scalar representation.
    #[must_use]
    pub const fn data_type(&self) -> DataType {
        self.data_type
    }

    /// Returns the payload layout.
    #[must_use]
    pub const fn layout(&self) -> TensorLayout {
        self.layout
    }

    /// Returns the logical tensor dimensions.
    #[must_use]
    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions[..self.rank]
    }

    /// Returns the logical element count.
    #[must_use]
    pub const fn elements(&self) -> u64 {
        self.elements
    }

    /// Returns the archive-relative aligned payload offset.
    #[must_use]
    pub const fn data_offset(&self) -> usize {
        self.data_offset
    }

    /// Returns the encoded payload bytes.
    #[must_use]
    pub const fn data(&self) -> &[u8] {
        self.data
    }
}

/// Borrows the validated contents of one `.runevox` archive.
#[derive(Debug)]
pub struct Archive<'archive> {
    model_kind: ModelKind,
    schema_version: u32,
    tensors: Vec<ArchivedTensor<'archive>>,
}

impl<'archive> Archive<'archive> {
    /// Parses and fully validates one canonical archive.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported header, malformed section, invalid
    /// tensor, noncanonical padding, or checksum mismatch.
    pub fn parse(encoded: &'archive [u8]) -> Result<Self, FormatError> {
        let header = decode_header(encoded)?;
        let tensors = decode_tensors(encoded, &header)?;
        Ok(Self {
            model_kind: header.model_kind,
            schema_version: header.schema_version,
            tensors,
        })
    }

    /// Returns the fixed component represented by the archive.
    #[must_use]
    pub const fn model_kind(&self) -> ModelKind {
        self.model_kind
    }

    /// Returns the component-specific schema version.
    #[must_use]
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Returns all tensors in canonical name order.
    #[must_use]
    pub fn tensors(&self) -> &[ArchivedTensor<'archive>] {
        &self.tensors
    }

    /// Finds a tensor by its canonical name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&ArchivedTensor<'archive>> {
        self.tensors
            .binary_search_by(|tensor| tensor.name.cmp(name))
            .ok()
            .map(|index| &self.tensors[index])
    }
}

/// Encodes borrowed tensors into one canonical `.runevox` archive.
///
/// Input order does not affect the output. Tensor names and payloads are copied
/// into the returned archive exactly once.
///
/// # Errors
///
/// Returns an error for an invalid schema version, tensor count, name, shape,
/// layout, payload, duplicate name, or overflowing archive size.
pub fn encode(
    model_kind: ModelKind,
    schema_version: u32,
    tensors: &[TensorInput<'_>],
) -> Result<Vec<u8>, FormatError> {
    let order = validate_and_order(schema_version, tensors)?;
    let (names_offset, data_offset) = archive_section_offsets(tensors)?;
    let mut encoded = vec![0; data_offset];
    encode_tensor_records(&mut encoded, tensors, &order, names_offset)?;
    encode_header(
        &mut encoded,
        model_kind,
        schema_version,
        tensors.len(),
        names_offset,
        data_offset,
    )?;
    Ok(encoded)
}

/// Validates encoder inputs and returns canonical tensor indices.
fn validate_and_order(
    schema_version: u32,
    tensors: &[TensorInput<'_>],
) -> Result<Vec<usize>, FormatError> {
    if schema_version == 0 {
        return Err(FormatError::new("schema version must be positive"));
    }
    if tensors.is_empty() || tensors.len() > MAX_TENSORS {
        return Err(FormatError::new(format!(
            "tensor count must be between 1 and {MAX_TENSORS}"
        )));
    }
    for tensor in tensors {
        validate_tensor(
            tensor.name,
            tensor.data_type,
            tensor.layout,
            tensor.dimensions,
            tensor.data,
        )?;
    }
    let mut order = (0..tensors.len()).collect::<Vec<_>>();
    order.sort_unstable_by(|left, right| tensors[*left].name.cmp(tensors[*right].name));
    for pair in order.windows(2) {
        if tensors[pair[0]].name == tensors[pair[1]].name {
            return Err(FormatError::new(format!(
                "duplicate tensor name {}",
                tensors[pair[0]].name
            )));
        }
    }
    Ok(order)
}

/// Computes the canonical name-table and data-section offsets.
fn archive_section_offsets(tensors: &[TensorInput<'_>]) -> Result<(usize, usize), FormatError> {
    let records_bytes = tensors
        .len()
        .checked_mul(RECORD_SIZE)
        .ok_or_else(|| FormatError::new("tensor record table overflows usize"))?;
    let names_offset = HEADER_SIZE
        .checked_add(records_bytes)
        .ok_or_else(|| FormatError::new("tensor name offset overflows usize"))?;
    let names_bytes = tensors.iter().try_fold(0_usize, |total, tensor| {
        total
            .checked_add(tensor.name.len())
            .ok_or_else(|| FormatError::new("tensor name table overflows usize"))
    })?;
    let names_end = names_offset
        .checked_add(names_bytes)
        .ok_or_else(|| FormatError::new("tensor name table range overflows usize"))?;
    Ok((names_offset, align_up(names_end, ALIGNMENT)?))
}

/// Writes sorted tensor records, names, alignment padding, and payloads.
fn encode_tensor_records(
    encoded: &mut Vec<u8>,
    tensors: &[TensorInput<'_>],
    order: &[usize],
    names_offset: usize,
) -> Result<(), FormatError> {
    let mut name_cursor = names_offset;
    for (record_index, tensor_index) in order.iter().copied().enumerate() {
        let tensor = &tensors[tensor_index];
        let record = HEADER_SIZE + record_index * RECORD_SIZE;
        encoded[name_cursor..name_cursor + tensor.name.len()]
            .copy_from_slice(tensor.name.as_bytes());
        let tensor_data_offset = align_up(encoded.len(), ALIGNMENT)?;
        encoded.resize(tensor_data_offset, 0);
        encoded.extend_from_slice(tensor.data);

        write_u64(encoded, record, to_u64(name_cursor, "tensor name offset")?)?;
        write_u32(
            encoded,
            record + 8,
            to_u32(tensor.name.len(), "tensor name length")?,
        )?;
        write_u16(encoded, record + 12, tensor.data_type.code())?;
        write_u16(encoded, record + 14, tensor.layout.code())?;
        write_u32(
            encoded,
            record + 16,
            to_u32(tensor.dimensions.len(), "tensor rank")?,
        )?;
        for (dimension_index, dimension) in tensor.dimensions.iter().enumerate() {
            write_u64(encoded, record + 24 + dimension_index * 8, *dimension)?;
        }
        write_u64(encoded, record + 56, element_count(tensor.dimensions)?)?;
        write_u64(
            encoded,
            record + 64,
            to_u64(tensor_data_offset, "tensor data offset")?,
        )?;
        write_u64(
            encoded,
            record + 72,
            to_u64(tensor.data.len(), "tensor data length")?,
        )?;
        write_u64(encoded, record + 80, xxh64(tensor.data))?;
        name_cursor += tensor.name.len();
    }
    Ok(())
}

/// Writes the fixed archive header after payload sizing is complete.
fn encode_header(
    encoded: &mut [u8],
    model_kind: ModelKind,
    schema_version: u32,
    tensor_count: usize,
    names_offset: usize,
    data_offset: usize,
) -> Result<(), FormatError> {
    encoded[..MAGIC.len()].copy_from_slice(&MAGIC);
    write_u16(encoded, 8, FORMAT_VERSION)?;
    write_u16(encoded, 10, model_kind.code())?;
    write_u32(encoded, 12, schema_version)?;
    write_u32(encoded, 16, to_u32(tensor_count, "tensor count")?)?;
    write_u32(encoded, 20, to_u32(RECORD_SIZE, "tensor record size")?)?;
    write_u64(encoded, 24, HEADER_SIZE as u64)?;
    write_u64(encoded, 32, to_u64(names_offset, "name table offset")?)?;
    write_u64(encoded, 40, to_u64(data_offset, "data section offset")?)?;
    let archive_size = to_u64(encoded.len(), "archive size")?;
    write_u64(encoded, 48, archive_size)?;
    let checksum = xxh64(&encoded[HEADER_SIZE..]);
    write_u64(encoded, CHECKSUM_OFFSET, checksum)
}

/// Stores validated archive header fields used during tensor decoding.
struct Header {
    model_kind: ModelKind,
    schema_version: u32,
    tensor_count: usize,
    names_offset: usize,
    data_offset: usize,
}

/// Decodes every tensor record and validates canonical section traversal.
fn decode_tensors<'archive>(
    encoded: &'archive [u8],
    header: &Header,
) -> Result<Vec<ArchivedTensor<'archive>>, FormatError> {
    let mut tensors = Vec::with_capacity(header.tensor_count);
    let mut name_cursor = header.names_offset;
    let mut data_cursor = header.data_offset;
    let mut previous_name: Option<&str> = None;
    for tensor_index in 0..header.tensor_count {
        let record = HEADER_SIZE + tensor_index * RECORD_SIZE;
        let (tensor, name_end, data_end) = decode_tensor(
            encoded,
            header,
            record,
            name_cursor,
            data_cursor,
            previous_name,
        )?;
        name_cursor = name_end;
        data_cursor = data_end;
        previous_name = Some(tensor.name);
        tensors.push(tensor);
    }
    require_zero(
        &encoded[name_cursor..header.data_offset],
        "name table padding",
    )?;
    if data_cursor != encoded.len() {
        return Err(FormatError::new("archive has trailing payload bytes"));
    }
    Ok(tensors)
}

/// Decodes one tensor record and its referenced name and payload.
fn decode_tensor<'archive>(
    encoded: &'archive [u8],
    header: &Header,
    record: usize,
    name_cursor: usize,
    data_cursor: usize,
    previous_name: Option<&str>,
) -> Result<(ArchivedTensor<'archive>, usize, usize), FormatError> {
    require_zero(
        &encoded[record + 20..record + 24],
        "tensor record reserved bytes",
    )?;
    require_zero(
        &encoded[record + 88..record + RECORD_SIZE],
        "tensor record tail",
    )?;
    let (name, name_end) = decode_name(encoded, header, record, name_cursor, previous_name)?;
    let data_type = DataType::from_code(read_u16(encoded, record + 12, "tensor data type")?)?;
    let layout = TensorLayout::from_code(read_u16(encoded, record + 14, "tensor layout")?)?;
    let (dimensions, rank) = decode_dimensions(encoded, record)?;
    let recorded_elements = read_u64(encoded, record + 56, "tensor element count")?;
    let (data_offset, data, data_end) = decode_payload(encoded, record, data_cursor)?;
    let elements = validate_tensor(name, data_type, layout, &dimensions[..rank], data)?;
    if recorded_elements != elements {
        return Err(FormatError::new(
            "tensor element count does not match its shape",
        ));
    }
    let recorded_checksum = read_u64(encoded, record + 80, "tensor checksum")?;
    if recorded_checksum != xxh64(data) {
        return Err(FormatError::new(format!(
            "tensor {name} checksum does not match"
        )));
    }
    Ok((
        ArchivedTensor {
            name,
            data_type,
            layout,
            dimensions,
            rank,
            elements,
            data_offset,
            data,
        },
        name_end,
        data_end,
    ))
}

/// Decodes one canonical contiguous tensor name.
fn decode_name<'archive>(
    encoded: &'archive [u8],
    header: &Header,
    record: usize,
    name_cursor: usize,
    previous_name: Option<&str>,
) -> Result<(&'archive str, usize), FormatError> {
    let name_offset = read_usize(encoded, record, "tensor name offset")?;
    let name_length = usize::try_from(read_u32(encoded, record + 8, "tensor name length")?)
        .map_err(|_| FormatError::new("tensor name length exceeds usize"))?;
    if name_offset != name_cursor {
        return Err(FormatError::new("tensor names are not contiguous"));
    }
    let name_end = name_offset
        .checked_add(name_length)
        .ok_or_else(|| FormatError::new("tensor name range overflows usize"))?;
    if name_end > header.data_offset {
        return Err(FormatError::new("tensor name is outside the name table"));
    }
    let name = str::from_utf8(&encoded[name_offset..name_end])
        .map_err(|_| FormatError::new("tensor name is not UTF-8"))?;
    validate_name(name)?;
    if previous_name.is_some_and(|previous| previous >= name) {
        return Err(FormatError::new("tensor names are not strictly sorted"));
    }
    Ok((name, name_end))
}

/// Decodes one fixed-width shape and checks unused dimension slots.
fn decode_dimensions(
    encoded: &[u8],
    record: usize,
) -> Result<([u64; MAX_RANK], usize), FormatError> {
    let rank = usize::try_from(read_u32(encoded, record + 16, "tensor rank")?)
        .map_err(|_| FormatError::new("tensor rank exceeds usize"))?;
    if !(1..=MAX_RANK).contains(&rank) {
        return Err(FormatError::new("tensor rank is outside 1 through 4"));
    }
    let mut dimensions = [0; MAX_RANK];
    for (dimension_index, dimension) in dimensions.iter_mut().enumerate() {
        *dimension = read_u64(
            encoded,
            record + 24 + dimension_index * 8,
            "tensor dimension",
        )?;
    }
    if dimensions[rank..].iter().any(|dimension| *dimension != 0) {
        return Err(FormatError::new("unused tensor dimensions are nonzero"));
    }
    Ok((dimensions, rank))
}

/// Decodes one aligned payload and validates its preceding padding.
fn decode_payload(
    encoded: &[u8],
    record: usize,
    data_cursor: usize,
) -> Result<(usize, &[u8], usize), FormatError> {
    let data_offset = read_usize(encoded, record + 64, "tensor data offset")?;
    let data_length = read_usize(encoded, record + 72, "tensor data length")?;
    let expected_offset = align_up(data_cursor, ALIGNMENT)?;
    if data_offset != expected_offset || data_offset > encoded.len() {
        return Err(FormatError::new("tensor payload offset is not canonical"));
    }
    require_zero(&encoded[data_cursor..data_offset], "tensor payload padding")?;
    let data_end = data_offset
        .checked_add(data_length)
        .ok_or_else(|| FormatError::new("tensor payload range overflows usize"))?;
    if data_end > encoded.len() {
        return Err(FormatError::new("tensor payload is outside the archive"));
    }
    Ok((data_offset, &encoded[data_offset..data_end], data_end))
}

/// Decodes and validates the fixed archive header and section boundaries.
fn decode_header(encoded: &[u8]) -> Result<Header, FormatError> {
    if encoded.len() < HEADER_SIZE {
        return Err(FormatError::new("archive is shorter than its header"));
    }
    if encoded[..MAGIC.len()] != MAGIC {
        return Err(FormatError::new("archive magic does not match"));
    }
    require_u16(encoded, 8, FORMAT_VERSION, "format version")?;
    let model_kind = ModelKind::from_code(read_u16(encoded, 10, "model kind")?)?;
    let schema_version = read_u32(encoded, 12, "schema version")?;
    if schema_version == 0 {
        return Err(FormatError::new("schema version must be positive"));
    }
    let tensor_count = usize::try_from(read_u32(encoded, 16, "tensor count")?)
        .map_err(|_| FormatError::new("tensor count exceeds usize"))?;
    if tensor_count == 0 || tensor_count > MAX_TENSORS {
        return Err(FormatError::new(format!(
            "tensor count must be between 1 and {MAX_TENSORS}"
        )));
    }
    require_u32(
        encoded,
        20,
        to_u32(RECORD_SIZE, "tensor record size")?,
        "tensor record size",
    )?;
    require_u64(encoded, 24, HEADER_SIZE as u64, "record table offset")?;
    require_u64(
        encoded,
        48,
        to_u64(encoded.len(), "archive size")?,
        "archive size",
    )?;
    if read_u64(encoded, CHECKSUM_OFFSET, "archive checksum")? != xxh64(&encoded[HEADER_SIZE..]) {
        return Err(FormatError::new("archive checksum does not match"));
    }

    let records_end = HEADER_SIZE
        .checked_add(
            tensor_count
                .checked_mul(RECORD_SIZE)
                .ok_or_else(|| FormatError::new("tensor record table overflows usize"))?,
        )
        .ok_or_else(|| FormatError::new("tensor record range overflows usize"))?;
    let names_offset = read_usize(encoded, 32, "name table offset")?;
    let data_offset = read_usize(encoded, 40, "data section offset")?;
    if names_offset != records_end {
        return Err(FormatError::new(
            "name table does not follow tensor records",
        ));
    }
    if data_offset < names_offset
        || !data_offset.is_multiple_of(ALIGNMENT)
        || data_offset > encoded.len()
    {
        return Err(FormatError::new("data section offset is invalid"));
    }
    Ok(Header {
        model_kind,
        schema_version,
        tensor_count,
        names_offset,
        data_offset,
    })
}

/// Validates one tensor and returns its checked logical element count.
fn validate_tensor(
    name: &str,
    data_type: DataType,
    layout: TensorLayout,
    dimensions: &[u64],
    data: &[u8],
) -> Result<u64, FormatError> {
    validate_name(name)?;
    if dimensions.is_empty() || dimensions.len() > MAX_RANK {
        return Err(FormatError::new("tensor rank is outside 1 through 4"));
    }
    if dimensions.contains(&0) {
        return Err(FormatError::new(format!(
            "tensor {name} has a zero dimension"
        )));
    }
    if layout == TensorLayout::InputMajorOutputPair {
        if data_type != DataType::PackedInt4 || dimensions.len() != 2 {
            return Err(FormatError::new(
                "input-major output-pair layout requires a rank-two packed INT4 tensor",
            ));
        }
        if !dimensions[1].is_multiple_of(2) {
            return Err(FormatError::new(
                "input-major output-pair layout requires paired outputs",
            ));
        }
    }
    if layout == TensorLayout::OutputChannelTile8 {
        if data_type != DataType::Float16 || dimensions.len() != 2 {
            return Err(FormatError::new(
                "output-channel tile-8 layout requires a rank-two float16 tensor",
            ));
        }
        if !dimensions[1].is_multiple_of(8) {
            return Err(FormatError::new(
                "output-channel tile-8 layout requires outputs divisible by 8",
            ));
        }
    }
    if layout == TensorLayout::InputTile8OutputPair {
        if data_type != DataType::Int8 || dimensions.len() != 2 {
            return Err(FormatError::new(
                "input-tile-8 output-pair layout requires a rank-two int8 tensor",
            ));
        }
        if !dimensions[0].is_multiple_of(8) || !dimensions[1].is_multiple_of(8) {
            return Err(FormatError::new(
                "input-tile-8 output-pair layout requires dimensions divisible by 8",
            ));
        }
    }
    if layout == TensorLayout::InputTile8OutputTile8 {
        if data_type != DataType::Int8 || dimensions.len() != 2 {
            return Err(FormatError::new(
                "input-tile-8 output-tile-8 layout requires a rank-two int8 tensor",
            ));
        }
        if !dimensions[0].is_multiple_of(8) || !dimensions[1].is_multiple_of(8) {
            return Err(FormatError::new(
                "input-tile-8 output-tile-8 layout requires dimensions divisible by 8",
            ));
        }
    }
    let elements = element_count(dimensions)?;
    let expected_bytes = usize::try_from(data_type.encoded_bytes(elements)?)
        .map_err(|_| FormatError::new("tensor byte count exceeds usize"))?;
    if data.len() != expected_bytes {
        return Err(FormatError::new(format!(
            "tensor {name} payload has {} bytes, expected {expected_bytes}",
            data.len()
        )));
    }
    validate_numeric_payload(name, data_type, data)?;
    Ok(elements)
}

/// Validates a canonical, bounded tensor name.
fn validate_name(name: &str) -> Result<(), FormatError> {
    if name.is_empty() || name.len() > MAX_NAME_BYTES {
        return Err(FormatError::new(format!(
            "tensor name length must be between 1 and {MAX_NAME_BYTES} bytes"
        )));
    }
    if !name.bytes().all(|value| {
        value.is_ascii_lowercase() || value.is_ascii_digit() || value == b'.' || value == b'_'
    }) {
        return Err(FormatError::new(format!(
            "tensor name {name:?} contains a noncanonical character"
        )));
    }
    Ok(())
}

/// Rejects non-finite floating-point payload values.
fn validate_numeric_payload(
    name: &str,
    data_type: DataType,
    data: &[u8],
) -> Result<(), FormatError> {
    let finite = match data_type {
        DataType::Float32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .all(|&bytes| f32::from_le_bytes(bytes).is_finite()),
        DataType::Float16 => data.as_chunks::<2>().0.iter().all(|&bytes| {
            let bits = u16::from_le_bytes(bytes);
            bits & 0x7c00 != 0x7c00
        }),
        DataType::BFloat16 => data.as_chunks::<2>().0.iter().all(|&bytes| {
            let bits = u16::from_le_bytes(bytes);
            bits & 0x7f80 != 0x7f80
        }),
        DataType::Float64 => data
            .as_chunks::<8>()
            .0
            .iter()
            .all(|&bytes| f64::from_le_bytes(bytes).is_finite()),
        DataType::Int8 | DataType::UInt8 | DataType::Int32 | DataType::PackedInt4 => true,
    };
    if !finite {
        return Err(FormatError::new(format!(
            "tensor {name} contains a non-finite value"
        )));
    }
    Ok(())
}

/// Multiplies tensor dimensions with overflow checking.
fn element_count(dimensions: &[u64]) -> Result<u64, FormatError> {
    dimensions.iter().try_fold(1_u64, |elements, dimension| {
        elements
            .checked_mul(*dimension)
            .ok_or_else(|| FormatError::new("tensor element count overflows u64"))
    })
}

/// Rounds an offset upward to a power-of-two alignment.
fn align_up(offset: usize, alignment: usize) -> Result<usize, FormatError> {
    assert!(alignment.is_power_of_two());
    offset
        .checked_add(alignment - 1)
        .map(|rounded| rounded & !(alignment - 1))
        .ok_or_else(|| FormatError::new("archive alignment overflows usize"))
}

/// Requires a byte range to contain only canonical zero padding.
fn require_zero(bytes: &[u8], label: &str) -> Result<(), FormatError> {
    if bytes.iter().any(|value| *value != 0) {
        return Err(FormatError::new(format!("{label} is nonzero")));
    }
    Ok(())
}

/// Converts one native length to its encoded 32-bit representation.
fn to_u32(value: usize, label: &str) -> Result<u32, FormatError> {
    u32::try_from(value).map_err(|_| FormatError::new(format!("{label} exceeds u32")))
}

/// Converts one native length to its encoded 64-bit representation.
fn to_u64(value: usize, label: &str) -> Result<u64, FormatError> {
    u64::try_from(value).map_err(|_| FormatError::new(format!("{label} exceeds u64")))
}

/// Writes one little-endian 16-bit integer into a checked range.
fn write_u16(encoded: &mut [u8], offset: usize, value: u16) -> Result<(), FormatError> {
    write_bytes(encoded, offset, value.to_le_bytes(), "u16 field")
}

/// Writes one little-endian 32-bit integer into a checked range.
fn write_u32(encoded: &mut [u8], offset: usize, value: u32) -> Result<(), FormatError> {
    write_bytes(encoded, offset, value.to_le_bytes(), "u32 field")
}

/// Writes one little-endian 64-bit integer into a checked range.
fn write_u64(encoded: &mut [u8], offset: usize, value: u64) -> Result<(), FormatError> {
    write_bytes(encoded, offset, value.to_le_bytes(), "u64 field")
}

/// Writes one fixed-width byte field into a checked range.
fn write_bytes<const WIDTH: usize>(
    encoded: &mut [u8],
    offset: usize,
    value: [u8; WIDTH],
    label: &str,
) -> Result<(), FormatError> {
    let end = offset
        .checked_add(WIDTH)
        .ok_or_else(|| FormatError::new(format!("{label} write range overflows usize")))?;
    let destination = encoded
        .get_mut(offset..end)
        .ok_or_else(|| FormatError::new(format!("{label} write is out of range")))?;
    destination.copy_from_slice(&value);
    Ok(())
}

/// Reads one little-endian 16-bit integer from a checked range.
fn read_u16(encoded: &[u8], offset: usize, label: &str) -> Result<u16, FormatError> {
    read_bytes(encoded, offset, label).map(u16::from_le_bytes)
}

/// Reads one little-endian 32-bit integer from a checked range.
fn read_u32(encoded: &[u8], offset: usize, label: &str) -> Result<u32, FormatError> {
    read_bytes(encoded, offset, label).map(u32::from_le_bytes)
}

/// Reads one little-endian 64-bit integer from a checked range.
fn read_u64(encoded: &[u8], offset: usize, label: &str) -> Result<u64, FormatError> {
    read_bytes(encoded, offset, label).map(u64::from_le_bytes)
}

/// Reads one encoded 64-bit offset into a native value.
fn read_usize(encoded: &[u8], offset: usize, label: &str) -> Result<usize, FormatError> {
    usize::try_from(read_u64(encoded, offset, label)?)
        .map_err(|_| FormatError::new(format!("{label} exceeds usize")))
}

/// Reads one fixed-width byte field from a checked range.
fn read_bytes<const WIDTH: usize>(
    encoded: &[u8],
    offset: usize,
    label: &str,
) -> Result<[u8; WIDTH], FormatError> {
    let end = offset
        .checked_add(WIDTH)
        .ok_or_else(|| FormatError::new(format!("{label} read range overflows usize")))?;
    encoded
        .get(offset..end)
        .ok_or_else(|| FormatError::new(format!("{label} read is out of range")))?
        .try_into()
        .map_err(|_| FormatError::new(format!("{label} width does not match")))
}

/// Requires one encoded 16-bit field to equal its canonical value.
fn require_u16(
    encoded: &[u8],
    offset: usize,
    expected: u16,
    label: &str,
) -> Result<(), FormatError> {
    let actual = read_u16(encoded, offset, label)?;
    if actual != expected {
        return Err(FormatError::new(format!(
            "{label} is {actual}, expected {expected}"
        )));
    }
    Ok(())
}

/// Requires one encoded 32-bit field to equal its canonical value.
fn require_u32(
    encoded: &[u8],
    offset: usize,
    expected: u32,
    label: &str,
) -> Result<(), FormatError> {
    let actual = read_u32(encoded, offset, label)?;
    if actual != expected {
        return Err(FormatError::new(format!(
            "{label} is {actual}, expected {expected}"
        )));
    }
    Ok(())
}

/// Requires one encoded 64-bit field to equal its canonical value.
fn require_u64(
    encoded: &[u8],
    offset: usize,
    expected: u64,
    label: &str,
) -> Result<(), FormatError> {
    let actual = read_u64(encoded, offset, label)?;
    if actual != expected {
        return Err(FormatError::new(format!(
            "{label} is {actual}, expected {expected}"
        )));
    }
    Ok(())
}

/// Reports invalid or noncanonical `RuneVox` model data.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FormatError {
    message: String,
}

impl FormatError {
    /// Creates an archive error with concise context.
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl Display for FormatError {
    /// Formats the archive error message.
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for FormatError {}

#[cfg(test)]
mod tests {
    //! Exercises canonical encoding and hostile archive validation.

    use super::{
        ALIGNMENT, Archive, CHECKSUM_OFFSET, DataType, FormatError, HEADER_SIZE, ModelKind,
        TensorInput, TensorLayout, encode, read_usize, write_u64,
    };
    use crate::checksum::xxh64;

    /// Encodes float32 fixture values without native-endian assumptions.
    fn float32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    /// Returns a deterministic two-tensor renderer fixture.
    fn encode_fixture() -> Vec<u8> {
        let weights = (0_u8..16).collect::<Vec<_>>();
        let scales = float32_bytes(&[0.25, 0.5, 0.75, 1.0]);
        encode(
            ModelKind::Renderer,
            1,
            &[
                TensorInput::new(
                    "decoder.weight_scales",
                    DataType::Float32,
                    TensorLayout::RowMajor,
                    &[4],
                    &scales,
                ),
                TensorInput::new(
                    "decoder.weight",
                    DataType::PackedInt4,
                    TensorLayout::InputMajorOutputPair,
                    &[8, 4],
                    &weights,
                ),
            ],
        )
        .expect("fixture must encode")
    }

    /// Round-trips metadata, data, ordering, lookup, and payload alignment.
    #[test]
    fn round_trips_archive() {
        let encoded = encode_fixture();
        let archive = Archive::parse(&encoded).expect("fixture must parse");

        assert_eq!(archive.model_kind(), ModelKind::Renderer);
        assert_eq!(archive.schema_version(), 1);
        assert_eq!(archive.tensors().len(), 2);
        assert_eq!(archive.tensors()[0].name(), "decoder.weight");
        assert_eq!(archive.tensors()[0].dimensions(), &[8, 4]);
        assert_eq!(archive.tensors()[0].elements(), 32);
        assert_eq!(archive.tensors()[0].data_type(), DataType::PackedInt4);
        assert_eq!(
            archive.tensors()[0].layout(),
            TensorLayout::InputMajorOutputPair
        );
        assert!(
            archive
                .tensors()
                .iter()
                .all(|tensor| tensor.data_offset().is_multiple_of(ALIGNMENT))
        );
        assert_eq!(
            archive
                .tensor("decoder.weight_scales")
                .expect("scale tensor must exist")
                .data()
                .len(),
            16
        );
        assert!(archive.tensor("missing").is_none());
    }

    /// Requires input order to have no effect on encoded bytes.
    #[test]
    fn encodes_deterministically() {
        let weights = (0_u8..16).collect::<Vec<_>>();
        let scales = float32_bytes(&[0.25, 0.5, 0.75, 1.0]);
        let weight = TensorInput::new(
            "decoder.weight",
            DataType::PackedInt4,
            TensorLayout::InputMajorOutputPair,
            &[8, 4],
            &weights,
        );
        let scale = TensorInput::new(
            "decoder.weight_scales",
            DataType::Float32,
            TensorLayout::RowMajor,
            &[4],
            &scales,
        );
        let first = encode(ModelKind::Renderer, 1, &[weight, scale]).expect("first must encode");
        let second = encode(ModelKind::Renderer, 1, &[scale, weight]).expect("second must encode");
        assert_eq!(first, second);
    }

    /// Rejects duplicate names before allocating payload storage.
    #[test]
    fn rejects_duplicate_names() {
        let bytes = [0_u8; 4];
        let tensor = TensorInput::new(
            "duplicate",
            DataType::Float32,
            TensorLayout::RowMajor,
            &[1],
            &bytes,
        );
        let error =
            encode(ModelKind::Flow, 1, &[tensor, tensor]).expect_err("duplicate names must fail");
        assert_eq!(error.to_string(), "duplicate tensor name duplicate");
    }

    /// Rejects a packed matrix whose output channels cannot form pairs.
    #[test]
    fn rejects_unpaired_int4_outputs() {
        let bytes = [0_u8; 12];
        let tensor = TensorInput::new(
            "weight",
            DataType::PackedInt4,
            TensorLayout::InputMajorOutputPair,
            &[8, 3],
            &bytes,
        );
        let error =
            encode(ModelKind::Renderer, 1, &[tensor]).expect_err("unpaired outputs must fail");
        assert_eq!(
            error.to_string(),
            "input-major output-pair layout requires paired outputs"
        );
    }

    /// Rejects a float16 matrix whose output channels cannot form tiles.
    #[test]
    fn rejects_incomplete_float16_output_tile() {
        let bytes = [0_u8; 28];
        let tensor = TensorInput::new(
            "weight",
            DataType::Float16,
            TensorLayout::OutputChannelTile8,
            &[2, 7],
            &bytes,
        );
        let error =
            encode(ModelKind::Renderer, 1, &[tensor]).expect_err("incomplete tile must fail");
        assert_eq!(
            error.to_string(),
            "output-channel tile-8 layout requires outputs divisible by 8"
        );
    }

    /// Rejects an INT8 matrix whose input width cannot form complete tiles.
    #[test]
    fn rejects_incomplete_int8_input_tile() {
        let bytes = [0_u8; 56];
        let tensor = TensorInput::new(
            "weight",
            DataType::Int8,
            TensorLayout::InputTile8OutputPair,
            &[7, 8],
            &bytes,
        );
        let error = encode(ModelKind::Flow, 1, &[tensor]).expect_err("incomplete tile must fail");
        assert_eq!(
            error.to_string(),
            "input-tile-8 output-pair layout requires dimensions divisible by 8"
        );
    }

    /// Rejects a current INT8 matrix whose output width cannot form a tile.
    #[test]
    fn rejects_incomplete_int8_output_tile() {
        let bytes = [0_u8; 56];
        let tensor = TensorInput::new(
            "weight",
            DataType::Int8,
            TensorLayout::InputTile8OutputTile8,
            &[8, 7],
            &bytes,
        );
        let error = encode(ModelKind::Flow, 2, &[tensor]).expect_err("incomplete tile must fail");
        assert_eq!(
            error.to_string(),
            "input-tile-8 output-tile-8 layout requires dimensions divisible by 8"
        );
    }

    /// Rejects non-finite model parameters at the writer boundary.
    #[test]
    fn rejects_non_finite_values() {
        let bytes = f32::NAN.to_le_bytes();
        let tensor = TensorInput::new(
            "weight",
            DataType::Float32,
            TensorLayout::RowMajor,
            &[1],
            &bytes,
        );
        let error = encode(ModelKind::Flow, 1, &[tensor]).expect_err("non-finite values must fail");
        assert_eq!(
            error.to_string(),
            "tensor weight contains a non-finite value"
        );

        let bytes = f64::INFINITY.to_le_bytes();
        let tensor = TensorInput::new(
            "parameter",
            DataType::Float64,
            TensorLayout::RowMajor,
            &[1],
            &bytes,
        );
        let error =
            encode(ModelKind::TextFrontend, 1, &[tensor]).expect_err("infinite values must fail");
        assert_eq!(
            error.to_string(),
            "tensor parameter contains a non-finite value"
        );
    }

    /// Detects payload corruption before exposing any tensors.
    #[test]
    fn rejects_checksum_mismatch() {
        let mut encoded = encode_fixture();
        let last = encoded.last_mut().expect("fixture is nonempty");
        *last ^= 1;
        let error = Archive::parse(&encoded).expect_err("corruption must fail");
        assert_eq!(error.to_string(), "archive checksum does not match");
    }

    /// Detects noncanonical padding even when the checksum was recomputed.
    #[test]
    fn rejects_nonzero_padding() -> Result<(), FormatError> {
        let mut encoded = encode_fixture();
        let data_offset = read_usize(&encoded, 40, "data offset")?;
        encoded[data_offset - 1] = 1;
        let checksum = xxh64(&encoded[HEADER_SIZE..]);
        write_u64(&mut encoded, CHECKSUM_OFFSET, checksum)?;
        let error = Archive::parse(&encoded).expect_err("nonzero padding must fail");
        assert_eq!(error.to_string(), "name table padding is nonzero");
        Ok(())
    }

    /// Rejects a truncated header without panicking.
    #[test]
    fn rejects_truncated_header() {
        let error = Archive::parse(&[0; HEADER_SIZE - 1]).expect_err("truncation must fail");
        assert_eq!(error.to_string(), "archive is shorter than its header");
    }

    /// Handles every fixture truncation and one-bit mutation without panicking.
    #[test]
    fn remains_total_for_corrupt_fixture_variants() {
        let encoded = encode_fixture();
        for length in 0..encoded.len() {
            let _result = Archive::parse(&encoded[..length]);
        }
        for byte_index in 0..encoded.len() {
            for bit_index in 0..8 {
                let mut corrupted = encoded.clone();
                corrupted[byte_index] ^= 1 << bit_index;
                let _result = Archive::parse(&corrupted);
            }
        }
    }
}
