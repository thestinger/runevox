//! Bounded, seek-safe Unix file descriptor range loading for Android asset descriptors.

use std::fs::File;
use std::os::fd::FromRawFd;
use std::os::unix::fs::FileExt;

use crate::error::NativeError;

/// Maximum byte length accepted for an English pronunciation lexicon asset (`16 MiB`).
pub(crate) const MAX_LEXICON_BYTES: usize = 16 * 1024 * 1024;
/// Maximum byte length accepted for a neural G2P tensor asset (`16 MiB`).
pub(crate) const MAX_G2P_BYTES: usize = 16 * 1024 * 1024;
/// Maximum byte length accepted for a `RuneVox` v8 base model archive (`32 MiB`).
pub(crate) const MAX_MODEL_BYTES: usize = 32 * 1024 * 1024;
/// Maximum byte length accepted for a `RuneVox` v8 plug-in `.rvvoice` speaker pack (`256 KiB`).
pub(crate) const MAX_VOICE_PACK_BYTES: usize = 256 * 1024;

/// Reads one bounded regular-file range `[start_offset, start_offset + declared_length)` through a
/// `CLOEXEC`-duplicated file descriptor without disturbing the caller's descriptor or seek offset.
///
/// Validates `fstat` regular-file type and file-size bounds *before* reserving heap memory so a
/// corrupted or oversized length declaration cannot force a large allocation.
pub(crate) fn read_fd_range(
    asset_name: &str,
    file_descriptor: i32,
    start_offset: i64,
    declared_length: i64,
    max_bytes: usize,
) -> Result<Vec<u8>, NativeError> {
    if file_descriptor < 0 {
        return Err(NativeError::new(format!(
            "{asset_name} file descriptor is negative"
        )));
    }
    let offset = u64::try_from(start_offset)
        .map_err(|_| NativeError::new(format!("{asset_name} offset is negative")))?;
    let length = usize::try_from(declared_length)
        .map_err(|_| NativeError::new(format!("{asset_name} length is invalid")))?;
    if length == 0 || length > max_bytes {
        return Err(NativeError::new(format!(
            "{asset_name} length {length} is out of bounds (1..={max_bytes})"
        )));
    }

    // SAFETY: `fcntl(F_DUPFD_CLOEXEC)` borrows the live caller FD without taking ownership and
    // returns a newly owned close-on-exec FD on success (or `-1` with errno on failure).
    let duplicated = unsafe { libc::fcntl(file_descriptor, libc::F_DUPFD_CLOEXEC, 0) };
    if duplicated < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    // SAFETY: `duplicated` is a valid, uniquely owned FD returned by `fcntl(F_DUPFD_CLOEXEC)`.
    let file = unsafe { File::from_raw_fd(duplicated) };

    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(NativeError::new(format!(
            "{asset_name} descriptor must refer to a regular file"
        )));
    }
    let length_u64 = u64::try_from(length)
        .map_err(|_| NativeError::new(format!("{asset_name} length exceeds u64")))?;
    let end_offset = offset
        .checked_add(length_u64)
        .ok_or_else(|| NativeError::new(format!("{asset_name} offset + length overflows u64")))?;
    if end_offset > meta.len() {
        return Err(NativeError::new(format!(
            "{asset_name} range [{offset}..{end_offset}) exceeds file size {}",
            meta.len()
        )));
    }

    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| NativeError::new(format!("out of memory loading {asset_name}")))?;
    bytes.resize(length, 0_u8);
    file.read_exact_at(&mut bytes, offset)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::os::fd::AsRawFd;

    use super::*;

    fn temp_file_with(payload: &[u8]) -> File {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let mut path = std::env::temp_dir();
        let pid = std::process::id();
        let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        path.push(format!("runevox_android_resource_test_{pid}_{seq}.bin"));
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("open temp file");
        let _ = std::fs::remove_file(&path);
        f.write_all(payload).expect("write payload");
        f.seek(SeekFrom::Start(3)).expect("seek caller fd");
        f
    }

    #[test]
    fn read_fd_range_reads_exact_slice_without_moving_caller_seek_or_closing_fd() {
        let mut f = temp_file_with(b"0123456789abcdef");
        let fd = f.as_raw_fd();
        let slice = read_fd_range("voice", fd, 4, 6, MAX_VOICE_PACK_BYTES).expect("read slice");
        assert_eq!(&slice, b"456789");

        // Caller FD must remain open and at its original seek position (3).
        assert_eq!(f.stream_position().expect("pos"), 3);
        let mut next = [0_u8; 2];
        f.read_exact(&mut next).expect("caller read");
        assert_eq!(&next, b"34");
    }

    #[test]
    fn read_fd_range_rejects_bad_fd_bounds_caps_and_overflow_before_allocating() {
        const {
            assert!(MAX_VOICE_PACK_BYTES < MAX_LEXICON_BYTES);
            assert!(MAX_LEXICON_BYTES == MAX_G2P_BYTES);
            assert!(MAX_G2P_BYTES < MAX_MODEL_BYTES);
        }

        let f = temp_file_with(b"abcdefgh");
        let fd = f.as_raw_fd();

        assert!(read_fd_range("voice", -1, 0, 4, 16).is_err());
        assert!(read_fd_range("voice", fd, -1, 4, 16).is_err());
        assert!(read_fd_range("voice", fd, 0, 0, 16).is_err());
        assert!(read_fd_range("voice", fd, 0, 17, 16).is_err());
        // Declared length within cap but past EOF is caught by fstat before allocation.
        assert!(read_fd_range("voice", fd, 4, 5, MAX_VOICE_PACK_BYTES).is_err());
        assert!(read_fd_range("voice", fd, i64::MAX, 4, MAX_VOICE_PACK_BYTES).is_err());
    }

    #[test]
    fn read_fd_range_rejects_non_regular_file_descriptors() {
        let dir = File::open(std::env::temp_dir()).expect("open temp dir");
        assert!(read_fd_range("dir", dir.as_raw_fd(), 0, 4, 64).is_err());
    }
}
