//! Host-testable engine registry managing multi-voice `RuneVox` v8 (`44.1 kHz`) handles,
//! lock-free voice preparation, reentrancy guards, and deterministic post-weight allocator
//! purging.

use std::error::Error;
use std::sync::{
    Arc, Mutex, MutexGuard, OnceLock, TryLockError,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use runevox_voice::v8::{BaseModelV8, PreparedVoiceV8};
use runevox_voice::{ChunkSchedule, PlanOptions, SlashDateOrder, StreamTiming, VoiceSynthesizerV8};

use crate::chunker::{ChunkSink, stream_audio_chunk};
use crate::error::NativeError;
use crate::handles::HandleTable;
use crate::utf16::{MAX_JNI_UTF16_UNITS, decode_utf16_with_map, seed_for_text};

/// Maximum concurrent engines allowed in one process.
pub(crate) const MAX_ENGINES: usize = 16;
/// Maximum total voices per v8 engine, including the pinned default voice (`handle == 0`).
pub(crate) const MAX_VOICES_PER_ENGINE: usize = 64;
/// Maximum additional dynamically loaded voices per v8 engine (`MAX_VOICES_PER_ENGINE - 1`).
const MAX_EXTRA_VOICES_PER_ENGINE: usize = MAX_VOICES_PER_ENGINE - 1;

/// Wrapper whose `Drop` implementation drops the inner heavy weights *first* and then invokes
/// `purge()`, guaranteeing allocator page purging runs only after the last `Arc` releases memory.
pub(crate) struct PurgeOnDrop<T> {
    inner: Option<T>,
    purge: fn(),
}

impl<T> PurgeOnDrop<T> {
    pub(crate) const fn new(inner: T, purge: fn()) -> Self {
        Self {
            inner: Some(inner),
            purge,
        }
    }

    pub(crate) fn get(&self) -> Result<&T, NativeError> {
        self.inner
            .as_ref()
            .ok_or_else(|| NativeError::new("engine backend already dropped"))
    }
}

impl<T> Drop for PurgeOnDrop<T> {
    fn drop(&mut self) {
        drop(self.inner.take());
        (self.purge)();
    }
}

/// RAII guard canceling a reserved `HandleTable` slot if an operation returns early before commit.
struct ReservationGuard<'a, T> {
    table: &'a Mutex<HandleTable<T>>,
    active: bool,
}

impl<'a, T> ReservationGuard<'a, T> {
    fn acquire(table: &'a Mutex<HandleTable<T>>, poisoned_msg: &str) -> Result<Self, NativeError> {
        let mut guard = table.lock().map_err(|_| NativeError::new(poisoned_msg))?;
        guard.reserve()?;
        drop(guard);
        Ok(Self {
            table,
            active: true,
        })
    }

    fn commit(mut self, value: T, poisoned_msg: &str) -> Result<i64, NativeError> {
        self.active = false;
        let mut guard = self.table.lock().map_err(|_| NativeError::new(poisoned_msg))?;
        guard.commit_reserved(value)
    }
}

impl<T> Drop for ReservationGuard<'_, T> {
    fn drop(&mut self) {
        if self.active
            && let Ok(mut guard) = self.table.lock()
        {
            guard.cancel_reservation();
        }
    }
}

/// Capacity permit bounding total live + draining engine backends across the registry.
///
/// Stored as the last field of `EngineHandle` so the slot is released only after `PurgeOnDrop`
/// finishes dropping model weights and purging allocator pages.
struct BackendPermit(Arc<AtomicUsize>);

impl Drop for BackendPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// Restores the pinned voice and date order on every exit from `synthesize_v8` so an idle
/// synthesizer retains neither a request's date order nor a dynamic voice's weights.
struct DefaultVoiceGuard<'a> {
    synth: MutexGuard<'a, VoiceSynthesizerV8>,
    default_voice: &'a Arc<PreparedVoiceV8>,
}

impl Drop for DefaultVoiceGuard<'_> {
    fn drop(&mut self) {
        self.synth.set_slash_date_order(SlashDateOrder::default());
        let _ = self.synth.set_voice(Arc::clone(self.default_voice));
    }
}

struct V8Engine {
    base: Arc<BaseModelV8>,
    default_voice: Arc<PreparedVoiceV8>,
    voices: Mutex<HandleTable<Arc<PreparedVoiceV8>>>,
    synth: Mutex<VoiceSynthesizerV8>,
}

struct EngineHandle {
    cancelled: AtomicBool,
    backend: PurgeOnDrop<Box<V8Engine>>,
    _permit: BackendPermit,
}

impl EngineHandle {
    fn sample_rate_hz(&self) -> Result<i32, NativeError> {
        let _ = self.backend.get()?;
        i32::try_from(StreamTiming::V8.sample_rate_hz)
            .map_err(|_| NativeError::new("sample rate exceeds i32"))
    }

    fn as_v8(&self) -> Result<&V8Engine, NativeError> {
        Ok(self.backend.get()?.as_ref())
    }
}

/// Parameters for `RuneVox` v8 streaming synthesis requests.
pub(crate) struct SynthRequest<'a> {
    /// UTF-16 code units supplied by Java/Kotlin (`CharArray`).
    pub(crate) text_utf16: &'a [u16],
    /// Requested playback speed multiplier (must be finite and positive).
    pub(crate) speed: f32,
    /// Requested pitch multiplier (must be finite and positive).
    pub(crate) pitch: f32,
    /// Caller preference for ambiguous numeric slash dates.
    pub(crate) slash_date_order: SlashDateOrder,
    /// Caller PCM16 byte buffer capacity (must be `>= 2`; rounded down to an even byte count).
    pub(crate) pcm_capacity_bytes: usize,
    /// Caller marker `IntArray` capacity in `i32` elements (`3` ints per word marker).
    pub(crate) max_marker_ints: usize,
}

/// Process-scoped (or test-scoped) registry managing live `RuneVox` v8 synthesis engines.
pub(crate) struct EngineRegistry {
    engines: Mutex<HandleTable<Arc<EngineHandle>>>,
    live_backends: OnceLock<Arc<AtomicUsize>>,
    max_engines: usize,
    purge: fn(),
}

impl EngineRegistry {
    /// Creates an empty registry that calls `purge` strictly after an engine's weights are dropped.
    pub(crate) const fn new(purge: fn()) -> Self {
        Self::new_with_limit(MAX_ENGINES, purge)
    }

    const fn new_with_limit(max_engines: usize, purge: fn()) -> Self {
        Self {
            engines: Mutex::new(HandleTable::new("Voice", max_engines)),
            live_backends: OnceLock::new(),
            max_engines,
            purge,
        }
    }

    fn acquire_backend_permit(&self) -> Result<BackendPermit, NativeError> {
        let counter = Arc::clone(self.live_backends.get_or_init(|| Arc::new(AtomicUsize::new(0))));
        loop {
            let current = counter.load(Ordering::Acquire);
            if current >= self.max_engines {
                return Err(NativeError::new(format!(
                    "Voice limit ({}) reached",
                    self.max_engines
                )));
            }
            if counter
                .compare_exchange_weak(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(BackendPermit(counter));
            }
        }
    }

    fn lookup(&self, handle: i64) -> Result<Arc<EngineHandle>, NativeError> {
        let table = self
            .engines
            .lock()
            .map_err(|_| NativeError::new("Voice handle table poisoned"))?;
        table.get(handle).map(Arc::clone)
    }

    /// Loads a multi-voice `RuneVox` v8 (`44.1 kHz`) engine sequentially via closures and returns
    /// its handle. The initial `.rvvoice` pack is pinned as the engine's default voice (`voice = 0`).
    pub(crate) fn create_v8(
        &self,
        load_lexicon: impl FnOnce() -> Result<Vec<u8>, NativeError>,
        load_g2p: impl FnOnce() -> Result<Vec<u8>, NativeError>,
        load_base: impl FnOnce() -> Result<Vec<u8>, NativeError>,
        load_default_voice: impl FnOnce() -> Result<Vec<u8>, NativeError>,
    ) -> Result<i64, NativeError> {
        let permit = self.acquire_backend_permit()?;
        let reservation =
            ReservationGuard::acquire(&self.engines, "Voice handle table poisoned")?;
        let synth = VoiceSynthesizerV8::from_loaders(
            load_lexicon,
            load_g2p,
            load_base,
            load_default_voice,
            ChunkSchedule::default_balanced(),
        )
        .map_err(|e| NativeError::new(e.to_string()))?;
        let base = Arc::clone(synth.base());
        let default_voice = Arc::clone(synth.voice());
        let v8 = V8Engine {
            base,
            default_voice,
            voices: Mutex::new(HandleTable::new("VoicePack", MAX_EXTRA_VOICES_PER_ENGINE)),
            synth: Mutex::new(synth),
        };
        let handle = Arc::new(EngineHandle {
            cancelled: AtomicBool::new(false),
            backend: PurgeOnDrop::new(Box::new(v8), self.purge),
            _permit: permit,
        });
        reservation.commit(handle, "Voice handle table poisoned")
    }

    /// Returns the native output PCM sample rate in Hz (`44_100` for `RuneVox` v8).
    pub(crate) fn sample_rate_hz(&self, engine_handle: i64) -> Result<i32, NativeError> {
        self.lookup(engine_handle)?.sample_rate_hz()
    }

    /// Updates only the engine's atomic cancellation flag; safe concurrently with synthesis.
    ///
    /// Lookup and cancellation store execute under the registry lock so a concurrent `destroy`
    /// cannot be undone by an in-flight `set_cancelled(false)` call.
    pub(crate) fn set_cancelled(&self, engine_handle: i64, cancelled: bool) {
        if let Ok(table) = self.engines.lock()
            && let Ok(engine) = table.get(engine_handle)
        {
            engine.cancelled.store(cancelled, Ordering::Release);
        }
    }

    /// Pre-folds a plug-in `.rvvoice` pack outside locks and registers a unique non-zero voice
    /// token scoped strictly to `engine_handle`.
    pub(crate) fn load_voice(
        &self,
        engine_handle: i64,
        load_voice_bytes: impl FnOnce() -> Result<Vec<u8>, NativeError>,
    ) -> Result<i64, NativeError> {
        let engine = self.lookup(engine_handle)?;
        let v8 = engine.as_v8()?;
        let reservation =
            ReservationGuard::acquire(&v8.voices, "Voice pack handle table poisoned")?;
        let base = Arc::clone(&v8.base);
        let raw_bytes = load_voice_bytes()?;
        let prepared = base
            .prepare_voice_bytes(&raw_bytes)
            .map_err(|e| NativeError::new(e.to_string()))?;
        drop(raw_bytes);
        drop(base);
        reservation.commit(prepared, "Voice pack handle table poisoned")
    }

    /// Unloads a previously loaded non-default voice token from a v8 engine.
    ///
    /// Returns `Ok(true)` if removed, `Ok(false)` if `voice_handle == 0` (the pinned default
    /// voice cannot be unloaded) or the token was already unloaded / unknown, and `Err` if
    /// `engine_handle` is invalid or not a v8 engine.
    pub(crate) fn unload_voice(
        &self,
        engine_handle: i64,
        voice_handle: i64,
    ) -> Result<bool, NativeError> {
        let engine = self.lookup(engine_handle)?;
        let v8 = engine.as_v8()?;
        if voice_handle == 0 {
            return Ok(false);
        }
        let removed: Option<Arc<PreparedVoiceV8>> = {
            let mut voices = v8
                .voices
                .lock()
                .map_err(|_| NativeError::new("Voice pack handle table poisoned"))?;
            voices.remove(voice_handle).unwrap_or_default()
        };
        let was_present = removed.is_some();
        drop(removed);
        Ok(was_present)
    }

    /// Streams `RuneVox` v8 (`44.1 kHz`) synthesis for `voice_handle` (`0` = pinned default voice)
    /// through `sink` and returns exact accepted frames.
    pub(crate) fn synthesize_v8(
        &self,
        engine_handle: i64,
        voice_handle: i64,
        request: &SynthRequest<'_>,
        sink: &mut impl ChunkSink,
    ) -> Result<i64, NativeError> {
        let prepared = validate_request(request)?;
        let engine = self.lookup(engine_handle)?;
        let v8 = engine.as_v8()?;

        // Snapshot the selected voice under a short lock before taking the synthesis lock so
        // concurrent voice loads/unloads never block on audio inference.
        let selected_voice = if voice_handle == 0 {
            Arc::clone(&v8.default_voice)
        } else {
            let voices = v8
                .voices
                .lock()
                .map_err(|_| NativeError::new("Voice pack handle table poisoned"))?;
            Arc::clone(voices.get(voice_handle)?)
        };

        let mut synth_guard = DefaultVoiceGuard {
            synth: try_lock_synth(&v8.synth)?,
            default_voice: &v8.default_voice,
        };
        synth_guard
            .synth
            .set_voice(selected_voice)
            .map_err(|e| NativeError::new(e.to_string()))?;
        synth_guard
            .synth
            .set_slash_date_order(request.slash_date_order);

        let mut pcm_scratch = Vec::new();
        let mut triples = Vec::with_capacity(64 * 3);
        let mut emitted_frames = 0_u64;

        synth_guard
            .synth
            .synthesize_with_markers(
                &prepared.text,
                request.speed,
                request.pitch,
                prepared.plan_seed,
                PlanOptions::v8_default(),
                &engine.cancelled,
                |audio, chunk_markers| -> Result<bool, Box<dyn Error>> {
                    Ok(stream_audio_chunk(
                        audio,
                        chunk_markers,
                        &prepared.utf16_at_byte,
                        prepared.max_utf16,
                        prepared.pcm_capacity_bytes,
                        request.max_marker_ints,
                        &engine.cancelled,
                        &mut pcm_scratch,
                        &mut triples,
                        &mut emitted_frames,
                        sink,
                    )?)
                },
            )
            .map_err(|e| NativeError::new(e.to_string()))?;

        i64::try_from(emitted_frames)
            .map_err(|_| NativeError::new("Voice sample count exceeds i64"))
    }

    /// Removes `engine_handle` from the registry, flags cancellation atomically under the
    /// registry lock, closes and drains any v8 loaded voice packs outside locks, and drops this
    /// reference so `PurgeOnDrop` purges allocator pages strictly after the final `Arc` releases
    /// model weights.
    pub(crate) fn destroy(&self, engine_handle: i64) -> Result<(), NativeError> {
        let removed = {
            let mut table = self
                .engines
                .lock()
                .map_err(|_| NativeError::new("Voice handle table poisoned"))?;
            let entry = table.remove(engine_handle)?;
            if let Some(engine) = entry.as_ref() {
                engine.cancelled.store(true, Ordering::Release);
            }
            entry
        };
        if let Some(engine) = removed {
            if let Ok(v8) = engine.as_v8() {
                let drained = v8
                    .voices
                    .lock()
                    .ok()
                    .map(|mut voices| voices.close_and_drain());
                drop(drained);
            }
            drop(engine);
        }
        Ok(())
    }
}

struct ValidatedRequest {
    text: String,
    utf16_at_byte: Vec<u32>,
    max_utf16: u32,
    plan_seed: u64,
    pcm_capacity_bytes: usize,
}

fn validate_request(request: &SynthRequest<'_>) -> Result<ValidatedRequest, NativeError> {
    if !request.speed.is_finite()
        || !request.pitch.is_finite()
        || request.speed <= 0.0
        || request.pitch <= 0.0
    {
        return Err(NativeError::new(
            "speed and pitch must be finite and positive",
        ));
    }
    if request.text_utf16.len() > MAX_JNI_UTF16_UNITS {
        return Err(NativeError::new(format!(
            "input UTF-16 length {} exceeds maximum {MAX_JNI_UTF16_UNITS}",
            request.text_utf16.len()
        )));
    }
    let pcm_capacity_bytes = (request.pcm_capacity_bytes / 2) * 2;
    if pcm_capacity_bytes == 0 {
        return Err(NativeError::new("PCM buffer is too small"));
    }
    let max_utf16 = u32::try_from(request.text_utf16.len())
        .map_err(|_| NativeError::new("UTF-16 length exceeds u32"))?;
    let (text, utf16_at_byte) = decode_utf16_with_map(request.text_utf16);
    let plan_seed = seed_for_text(&text);
    Ok(ValidatedRequest {
        text,
        utf16_at_byte,
        max_utf16,
        plan_seed,
        pcm_capacity_bytes,
    })
}

fn try_lock_synth<T>(mutex: &Mutex<T>) -> Result<std::sync::MutexGuard<'_, T>, NativeError> {
    match mutex.try_lock() {
        Ok(guard) => Ok(guard),
        Err(TryLockError::WouldBlock) => Err(NativeError::new(
            "Voice synthesis is already active on this handle",
        )),
        Err(TryLockError::Poisoned(_)) => Err(NativeError::new("Voice session poisoned")),
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicUsize;

    use super::*;

    static DROP_ORDER_LOG: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    static PURGE_COUNT: AtomicUsize = AtomicUsize::new(0);

    fn record_purge() {
        PURGE_COUNT.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut log) = DROP_ORDER_LOG.lock() {
            log.push("purge");
        }
    }

    struct WeightSentinel;
    impl Drop for WeightSentinel {
        fn drop(&mut self) {
            if let Ok(mut log) = DROP_ORDER_LOG.lock() {
                log.push("weights");
            }
        }
    }

    #[test]
    fn purge_on_drop_runs_strictly_after_inner_weights_drop_on_last_arc() {
        DROP_ORDER_LOG.lock().expect("log").clear();
        let before = PURGE_COUNT.load(Ordering::SeqCst);

        let a = Arc::new(PurgeOnDrop::new(WeightSentinel, record_purge));
        let b = Arc::clone(&a);
        drop(a);
        assert_eq!(PURGE_COUNT.load(Ordering::SeqCst), before);
        drop(b);
        assert_eq!(PURGE_COUNT.load(Ordering::SeqCst), before + 1);
        assert_eq!(*DROP_ORDER_LOG.lock().expect("log"), vec!["weights", "purge"]);
    }

    #[test]
    fn request_validation_rejects_bad_speed_pitch_buffer_and_oversized_utf16() {
        let reg = EngineRegistry::new(|| {});
        let mut sink = NullSink;
        let ok_text = [u16::from(b'h'), u16::from(b'i')];

        for &(speed, pitch, cap, expected_substr) in &[
            (0.0_f32, 1.0_f32, 16_usize, "speed and pitch"),
            (-1.0, 1.0, 16, "speed and pitch"),
            (f32::NAN, 1.0, 16, "speed and pitch"),
            (1.0, f32::INFINITY, 16, "speed and pitch"),
            (1.0, 1.0, 0, "PCM buffer"),
            (1.0, 1.0, 1, "PCM buffer"),
        ] {
            let req = SynthRequest {
                text_utf16: &ok_text,
                speed,
                pitch,
                slash_date_order: SlashDateOrder::default(),
                pcm_capacity_bytes: cap,
                max_marker_ints: 12,
            };
            let direct = validate_request(&req)
                .err()
                .expect("direct validation must reject invalid params");
            assert!(
                direct.to_string().contains(expected_substr),
                "unexpected validation error: {direct}"
            );
            let v8_err = reg
                .synthesize_v8(1, 0, &req, &mut sink)
                .expect_err("v8 must validate before lookup");
            assert!(v8_err.to_string().contains(expected_substr));
        }

        let huge = vec![u16::from(b'a'); MAX_JNI_UTF16_UNITS + 1];
        let req = SynthRequest {
            text_utf16: &huge,
            speed: 1.0,
            pitch: 1.0,
            slash_date_order: SlashDateOrder::default(),
            pcm_capacity_bytes: 16,
            max_marker_ints: 12,
        };
        let huge_err = validate_request(&req)
            .err()
            .expect("oversized UTF-16 must fail validation");
        assert!(huge_err.to_string().contains("UTF-16 length"));
        let v8_huge_err = reg
            .synthesize_v8(1, 0, &req, &mut sink)
            .expect_err("v8 must reject oversized UTF-16 before lookup");
        assert!(v8_huge_err.to_string().contains("UTF-16 length"));
    }

    struct NullSink;
    impl ChunkSink for NullSink {
        fn emit(&mut self, _pcm_bytes: &[i8], _marker_triples: &[i32]) -> Result<bool, NativeError> {
            Ok(true)
        }
    }

    struct CollectSink {
        pcm: Vec<i8>,
        triples: Vec<i32>,
        stop_after_bytes: Option<usize>,
    }

    impl ChunkSink for CollectSink {
        fn emit(&mut self, pcm_bytes: &[i8], marker_triples: &[i32]) -> Result<bool, NativeError> {
            if let Some(limit) = self.stop_after_bytes
                && self.pcm.len() >= limit
            {
                return Ok(false);
            }
            self.pcm.extend_from_slice(pcm_bytes);
            self.triples.extend_from_slice(marker_triples);
            Ok(true)
        }
    }

    struct ReentrantSink<'a> {
        reg: &'a EngineRegistry,
        eng: i64,
        req: &'a SynthRequest<'a>,
        saw_reentrant_err: bool,
    }

    impl ChunkSink for ReentrantSink<'_> {
        fn emit(&mut self, _pcm: &[i8], _triples: &[i32]) -> Result<bool, NativeError> {
            if !self.saw_reentrant_err {
                let res = self.reg.synthesize_v8(self.eng, 0, self.req, &mut NullSink);
                self.saw_reentrant_err = res.is_err();
            }
            Ok(false)
        }
    }

    static V8_PURGES: AtomicUsize = AtomicUsize::new(0);
    fn count_v8_purge() {
        V8_PURGES.fetch_add(1, Ordering::SeqCst);
    }

    struct DestroyDuringCallbackSink<'a> {
        reg: &'a EngineRegistry,
        eng: i64,
        lex_path: &'a Path,
        g2p_path: &'a Path,
        base_path: &'a Path,
        voice_path: &'a Path,
        destroyed_in_callback: bool,
        replacement_rejected_while_draining: bool,
    }

    impl ChunkSink for DestroyDuringCallbackSink<'_> {
        fn emit(&mut self, _pcm: &[i8], _triples: &[i32]) -> Result<bool, NativeError> {
            if !self.destroyed_in_callback {
                self.reg.destroy(self.eng)?;
                self.destroyed_in_callback = true;
                // Even though the handle was removed from the table, the backend is still live on
                // this synthesis call stack, so a 1-engine registry must reject a replacement!
                let replacement = self.reg.create_v8(
                    || read_asset(self.lex_path),
                    || read_asset(self.g2p_path),
                    || read_asset(self.base_path),
                    || read_asset(self.voice_path),
                );
                self.replacement_rejected_while_draining = replacement.is_err();
            }
            Ok(true)
        }
    }

    fn read_asset(path: &Path) -> Result<Vec<u8>, NativeError> {
        std::fs::read(path).map_err(Into::into)
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn v8_end_to_end_multi_voice_switch_reentrancy_and_cancellation() {
        // Locate workspace frontend assets and optional v8 packed models (set RUNEVOX_V8_TEST_DIR
        // or place assets under data/runevox_v8/android to exercise live synthesis).
        let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let lex_path = workspace.join("data/runevox_v7/android/lexicon-v2.bin");
        let g2p_path = workspace.join("data/stage2_v3/android/g2p-v2.tensors");
        let explicit_dir = std::env::var_os("RUNEVOX_V8_TEST_DIR").map(PathBuf::from);
        let v8_dir = explicit_dir
            .clone()
            .unwrap_or_else(|| workspace.join("data/runevox_v8/android"));
        if explicit_dir.is_none() && !v8_dir.exists() {
            return;
        }
        let base_path = v8_dir.join("base-en-44k.runevox");
        let voice_a_path = v8_dir.join("voices/hifi_6097.rvvoice");
        let voice_b_path = v8_dir.join("voices/hifi_92.rvvoice");
        for required in [&lex_path, &g2p_path, &base_path, &voice_a_path, &voice_b_path] {
            assert!(
                required.is_file(),
                "missing required v8 test asset: {}",
                required.display()
            );
        }

        let reg = EngineRegistry::new(count_v8_purge);
        let eng_a = reg
            .create_v8(
                || read_asset(&lex_path),
                || read_asset(&g2p_path),
                || read_asset(&base_path),
                || read_asset(&voice_a_path),
            )
            .expect("create v8 engine A");
        assert_eq!(reg.sample_rate_hz(eng_a).expect("sr"), 44_100);

        let text_u16: Vec<u16> = "Hello world.".encode_utf16().collect();
        let req = SynthRequest {
            text_utf16: &text_u16,
            speed: 1.0,
            pitch: 1.0,
            slash_date_order: SlashDateOrder::default(),
            pcm_capacity_bytes: 8192,
            max_marker_ints: 64 * 3,
        };

        // Pre-set cancellation produces zero frames; clearing cancellation restores synthesis.
        reg.set_cancelled(eng_a, true);
        let mut cancelled_sink = CollectSink {
            pcm: Vec::new(),
            triples: Vec::new(),
            stop_after_bytes: None,
        };
        let zero_frames = reg
            .synthesize_v8(eng_a, 0, &req, &mut cancelled_sink)
            .expect("cancelled synth");
        assert_eq!(zero_frames, 0);
        assert_eq!(cancelled_sink.pcm, [] as [i8; 0]);
        reg.set_cancelled(eng_a, false);

        // Synthesize with default voice (0) -> A1.
        let mut sink_a1 = CollectSink {
            pcm: Vec::new(),
            triples: Vec::new(),
            stop_after_bytes: None,
        };
        let frames_a1 = reg
            .synthesize_v8(eng_a, 0, &req, &mut sink_a1)
            .expect("synth A1");
        assert_eq!(usize::try_from(frames_a1).expect("frames") * 2, sink_a1.pcm.len());
        assert!(frames_a1 > 4410);
        assert_ne!(sink_a1.triples.len(), 0);

        // Load voice B and synthesize -> B.
        let voice_b = reg
            .load_voice(eng_a, || read_asset(&voice_b_path))
            .expect("load voice B");
        assert_ne!(voice_b, 0);
        let mut sink_b = CollectSink {
            pcm: Vec::new(),
            triples: Vec::new(),
            stop_after_bytes: None,
        };
        let frames_b = reg
            .synthesize_v8(eng_a, voice_b, &req, &mut sink_b)
            .expect("synth B");
        assert_eq!(usize::try_from(frames_b).expect("frames") * 2, sink_b.pcm.len());
        assert_ne!(sink_a1.pcm, sink_b.pcm);

        // Switch back to default voice (0) -> A2 must match A1 bit-exact!
        let mut sink_a2 = CollectSink {
            pcm: Vec::new(),
            triples: Vec::new(),
            stop_after_bytes: None,
        };
        let frames_a2 = reg
            .synthesize_v8(eng_a, 0, &req, &mut sink_a2)
            .expect("synth A2");
        assert_eq!(frames_a2, frames_a1);
        assert_eq!(sink_a2.pcm, sink_a1.pcm);
        assert_eq!(sink_a2.triples, sink_a1.triples);

        // Keep the voice, text and seed fixed while switching date order on the same engine.
        let date: Vec<u16> = "📅 [03/04/2026](https://example.org)"
            .encode_utf16()
            .collect();
        let render_date = |slash_date_order| {
            let date_req = SynthRequest {
                text_utf16: &date,
                slash_date_order,
                ..req
            };
            let mut sink = CollectSink {
                pcm: Vec::new(),
                triples: Vec::new(),
                stop_after_bytes: None,
            };
            reg.synthesize_v8(eng_a, 0, &date_req, &mut sink)
                .expect("synthesize localized date");
            let (markers, _) = sink.triples.as_chunks::<3>();
            assert!(markers.iter().any(|m| m[1..] == [4, 14]));
            sink.pcm
        };
        let march = render_date(SlashDateOrder::MonthFirst);
        assert_ne!(march, render_date(SlashDateOrder::DayFirst));
        assert_eq!(march, render_date(SlashDateOrder::MonthFirst));

        // Reentrant synthesis from inside sink must return an error instead of deadlocking.
        let mut re_sink = ReentrantSink {
            reg: &reg,
            eng: eng_a,
            req: &req,
            saw_reentrant_err: false,
        };
        let _ = reg
            .synthesize_v8(eng_a, 0, &req, &mut re_sink)
            .expect("outer synth returns cleanly after early stop");
        assert!(re_sink.saw_reentrant_err);

        // Mid-utterance stop reports exact accepted frames, and a subsequent utterance succeeds.
        let mut cancel_sink = CollectSink {
            pcm: Vec::new(),
            triples: Vec::new(),
            stop_after_bytes: Some(4096),
        };
        let partial_frames = reg
            .synthesize_v8(eng_a, voice_b, &req, &mut cancel_sink)
            .expect("partial synth");
        assert_eq!(
            usize::try_from(partial_frames).expect("frames") * 2,
            cancel_sink.pcm.len()
        );
        assert!(partial_frames > 0 && partial_frames < frames_b);

        // Default voice cannot be unloaded; voice B can be unloaded once and its weights are freed
        // immediately because `synthesize_v8` restores the pinned default voice on exit.
        let voice_b_weak = {
            let eng = reg.lookup(eng_a).expect("lookup");
            let v8 = eng.as_v8().expect("v8");
            let voices = v8.voices.lock().expect("voices");
            Arc::downgrade(voices.get(voice_b).expect("voice_b present"))
        };
        assert!(!reg.unload_voice(eng_a, 0).expect("unload default"));
        assert!(reg.unload_voice(eng_a, voice_b).expect("unload B"));
        assert!(
            voice_b_weak.upgrade().is_none(),
            "unloaded last-used voice must be freed immediately"
        );
        assert!(!reg.unload_voice(eng_a, voice_b).expect("double unload B"));
        assert!(reg.synthesize_v8(eng_a, voice_b, &req, &mut NullSink).is_err());

        // Cross-engine voice token isolation: voice loaded on engine 2 cannot be used on eng_a.
        let eng_2 = reg
            .create_v8(
                || read_asset(&lex_path),
                || read_asset(&g2p_path),
                || read_asset(&base_path),
                || read_asset(&voice_a_path),
            )
            .expect("create v8 engine 2");
        let foreign_voice = reg
            .load_voice(eng_2, || read_asset(&voice_b_path))
            .expect("load foreign voice");
        assert!(
            reg.synthesize_v8(eng_a, foreign_voice, &req, &mut NullSink)
                .is_err()
        );

        let before = V8_PURGES.load(Ordering::SeqCst);
        reg.destroy(eng_a).expect("destroy A");
        assert_eq!(V8_PURGES.load(Ordering::SeqCst), before + 1);
        reg.destroy(eng_2).expect("destroy 2");
        assert_eq!(V8_PURGES.load(Ordering::SeqCst), before + 2);
        // Double destroy is a clean no-op.
        reg.destroy(eng_a).expect("double destroy A");
        assert_eq!(V8_PURGES.load(Ordering::SeqCst), before + 2);

        // Teardown during active synthesis must retain the engine capacity permit until the
        // draining backend drops, then allow creating a replacement cleanly.
        let bounded = EngineRegistry::new_with_limit(1, count_v8_purge);
        let bounded_eng = bounded
            .create_v8(
                || read_asset(&lex_path),
                || read_asset(&g2p_path),
                || read_asset(&base_path),
                || read_asset(&voice_a_path),
            )
            .expect("create bounded v8");
        let mut drain_sink = DestroyDuringCallbackSink {
            reg: &bounded,
            eng: bounded_eng,
            lex_path: &lex_path,
            g2p_path: &g2p_path,
            base_path: &base_path,
            voice_path: &voice_a_path,
            destroyed_in_callback: false,
            replacement_rejected_while_draining: false,
        };
        let _ = bounded
            .synthesize_v8(bounded_eng, 0, &req, &mut drain_sink)
            .expect("synth stops cleanly on destroy");
        assert!(drain_sink.destroyed_in_callback);
        assert!(drain_sink.replacement_rejected_while_draining);
        let replacement = bounded
            .create_v8(
                || read_asset(&lex_path),
                || read_asset(&g2p_path),
                || read_asset(&base_path),
                || read_asset(&voice_a_path),
            )
            .expect("replacement succeeds once draining backend drops");
        bounded.destroy(replacement).expect("destroy replacement");
    }
}
