//! Thin Android JNI entry points for `app.grapheneos.speechservices.tts.NativeVoice`.
//!
//! Exposes the multi-voice `RuneVox` v8 (`44.1 kHz`) lifecycle and streaming synthesis exports.

use jni::{
    EnvUnowned,
    errors::ThrowRuntimeExAndDefault,
    jni_sig, jni_str,
    objects::{JByteArray, JCharArray, JIntArray, JLongArray, JObject, JValue},
    sys::{jboolean, jfloat, jint, jlong},
};
use runevox_voice::SlashDateOrder;

use super::purge_allocator;
use crate::chunker::ChunkSink;
use crate::engine::{EngineRegistry, SynthRequest};
use crate::error::NativeError;
use crate::resource::{
    MAX_G2P_BYTES, MAX_LEXICON_BYTES, MAX_MODEL_BYTES, MAX_VOICE_PACK_BYTES, read_fd_range,
};
use crate::utf16::MAX_JNI_UTF16_UNITS;

static REGISTRY: EngineRegistry = EngineRegistry::new(purge_allocator);

struct JniChunkSink<'env, 'local> {
    env: &'env mut jni::Env<'local>,
    output: &'env JByteArray<'local>,
    markers_arr: &'env JIntArray<'local>,
    sink: &'env JObject<'local>,
}

impl ChunkSink for JniChunkSink<'_, '_> {
    fn emit(&mut self, pcm_bytes: &[i8], marker_triples: &[i32]) -> Result<bool, NativeError> {
        if !marker_triples.is_empty() {
            self.markers_arr.set_region(self.env, 0, marker_triples)?;
        }
        if !pcm_bytes.is_empty() {
            self.output.set_region(self.env, 0, pcm_bytes)?;
        }
        let byte_count = jint::try_from(pcm_bytes.len())
            .map_err(|_| NativeError::new("PCM byte count overflow"))?;
        let marker_count = jint::try_from(marker_triples.len() / 3)
            .map_err(|_| NativeError::new("marker count overflow"))?;
        let keep = self
            .env
            .call_method(
                self.sink,
                jni_str!("onChunk"),
                jni_sig!((jint, jint) -> bool),
                &[JValue::Int(byte_count), JValue::Int(marker_count)],
            )?
            .z()?;
        Ok(keep)
    }
}

fn read_jni_utf16(
    env: &mut jni::Env<'_>,
    text_utf16: &JCharArray<'_>,
) -> Result<Vec<u16>, NativeError> {
    let utf16_len = text_utf16.len(env)?;
    if utf16_len > MAX_JNI_UTF16_UNITS {
        return Err(NativeError::new(format!(
            "input UTF-16 length {utf16_len} exceeds maximum {MAX_JNI_UTF16_UNITS}"
        )));
    }
    let mut utf16 = vec![0_u16; utf16_len];
    if utf16_len > 0 {
        text_utf16.get_region(env, 0, &mut utf16)?;
    }
    Ok(utf16)
}

/// Loads four bounded Android resource ranges (`lexicon`, `G2P`, `base-en-44k.runevox`,
/// default `.rvvoice`) into a `44.1 kHz` multi-voice `RuneVox` v8 streaming synthesizer.
#[allow(non_snake_case)]
#[unsafe(no_mangle)]
pub extern "system" fn Java_app_grapheneos_speechservices_tts_NativeVoice_nativeCreateV8<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _this: JObject<'local>,
    fds: JIntArray<'local>,
    offsets: JLongArray<'local>,
    lengths: JLongArray<'local>,
) -> jlong {
    unowned_env
        .with_env(|env| -> Result<jlong, NativeError> {
            if fds.len(env)? != 4 || offsets.len(env)? != 4 || lengths.len(env)? != 4 {
                return Err(NativeError::new("four RuneVox v8 resources required"));
            }
            let mut descriptors = [0_i32; 4];
            let mut starts = [0_i64; 4];
            let mut sizes = [0_i64; 4];
            fds.get_region(env, 0, &mut descriptors)?;
            offsets.get_region(env, 0, &mut starts)?;
            lengths.get_region(env, 0, &mut sizes)?;
            REGISTRY.create_v8(
                || read_fd_range("lexicon", descriptors[0], starts[0], sizes[0], MAX_LEXICON_BYTES),
                || read_fd_range("G2P", descriptors[1], starts[1], sizes[1], MAX_G2P_BYTES),
                || {
                    read_fd_range(
                        "runevox-v8-base",
                        descriptors[2],
                        starts[2],
                        sizes[2],
                        MAX_MODEL_BYTES,
                    )
                },
                || {
                    read_fd_range(
                        "runevox-v8-voice",
                        descriptors[3],
                        starts[3],
                        sizes[3],
                        MAX_VOICE_PACK_BYTES,
                    )
                },
            )
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

/// Returns the native output PCM sample rate in Hz (`44_100` for `RuneVox` v8).
#[allow(non_snake_case)]
#[unsafe(no_mangle)]
pub extern "system" fn Java_app_grapheneos_speechservices_tts_NativeVoice_nativeGetSampleRate<
    'local,
>(
    mut unowned_env: EnvUnowned<'local>,
    _this: JObject<'local>,
    handle: jlong,
) -> jint {
    unowned_env
        .with_env(|_| REGISTRY.sample_rate_hz(handle))
        .resolve::<ThrowRuntimeExAndDefault>()
}

/// Pre-folds an additional plug-in `.rvvoice` pack (`<= 256 KiB`) for a `RuneVox` v8 engine and
/// returns its unique non-zero engine-scoped voice token.
#[allow(non_snake_case)]
#[unsafe(no_mangle)]
pub extern "system" fn Java_app_grapheneos_speechservices_tts_NativeVoice_nativeLoadVoice<
    'local,
>(
    mut unowned_env: EnvUnowned<'local>,
    _this: JObject<'local>,
    handle: jlong,
    fd: jint,
    offset: jlong,
    length: jlong,
) -> jlong {
    unowned_env
        .with_env(|_| {
            REGISTRY.load_voice(handle, || {
                read_fd_range("runevox-v8-voice", fd, offset, length, MAX_VOICE_PACK_BYTES)
            })
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

/// Unloads a previously loaded non-default voice token from a `RuneVox` v8 engine.
#[allow(non_snake_case)]
#[unsafe(no_mangle)]
pub extern "system" fn Java_app_grapheneos_speechservices_tts_NativeVoice_nativeUnloadVoice<
    'local,
>(
    mut unowned_env: EnvUnowned<'local>,
    _this: JObject<'local>,
    handle: jlong,
    voice: jlong,
) -> jboolean {
    unowned_env
        .with_env(|_| REGISTRY.unload_voice(handle, voice))
        .resolve::<ThrowRuntimeExAndDefault>()
}

/// Updates only teardown cancellation state; safe concurrently alongside active inference.
#[allow(non_snake_case)]
#[unsafe(no_mangle)]
pub extern "system" fn Java_app_grapheneos_speechservices_tts_NativeVoice_nativeSetCancelled<
    'local,
>(
    mut unowned_env: EnvUnowned<'local>,
    _this: JObject<'local>,
    handle: jlong,
    cancelled: jboolean,
) {
    let (): () = unowned_env
        .with_env(|_| -> Result<(), NativeError> {
            REGISTRY.set_cancelled(handle, cancelled);
            Ok(())
        })
        .resolve::<ThrowRuntimeExAndDefault>();
}

/// Streams `RuneVox` v8 (`44.1 kHz`) PCM16 little-endian audio and batched word-range markers
/// for `voice` (`0` selects the pinned default voice) through `sink.onChunk`, returning exact
/// accepted PCM frames. `day_first` resolves ambiguous slash dates for this request only.
#[allow(non_snake_case, clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub extern "system" fn Java_app_grapheneos_speechservices_tts_NativeVoice_nativeSynthesize<
    'local,
>(
    mut unowned_env: EnvUnowned<'local>,
    _this: JObject<'local>,
    handle: jlong,
    voice: jlong,
    text_utf16: JCharArray<'local>,
    speed: jfloat,
    pitch: jfloat,
    day_first: jboolean,
    output: JByteArray<'local>,
    markers_arr: JIntArray<'local>,
    sink: JObject<'local>,
) -> jlong {
    unowned_env
        .with_env(|env| -> Result<jlong, NativeError> {
            let utf16 = read_jni_utf16(env, &text_utf16)?;
            let pcm_capacity_bytes = output.len(env)?;
            let max_marker_ints = markers_arr.len(env)?;
            let request = SynthRequest {
                text_utf16: &utf16,
                speed,
                pitch,
                slash_date_order: if day_first {
                    SlashDateOrder::DayFirst
                } else {
                    SlashDateOrder::MonthFirst
                },
                pcm_capacity_bytes,
                max_marker_ints,
            };
            let mut jni_sink = JniChunkSink {
                env,
                output: &output,
                markers_arr: &markers_arr,
                sink: &sink,
            };
            REGISTRY.synthesize_v8(handle, voice, &request, &mut jni_sink)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

/// Removes a handle from the registry, flags cancellation, and schedules allocator page purging
/// strictly after the final `Arc` drops the model weights.
#[allow(non_snake_case)]
#[unsafe(no_mangle)]
pub extern "system" fn Java_app_grapheneos_speechservices_tts_NativeVoice_nativeDestroy<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _this: JObject<'local>,
    handle: jlong,
) {
    let (): () = unowned_env
        .with_env(|_| REGISTRY.destroy(handle))
        .resolve::<ThrowRuntimeExAndDefault>();
}
