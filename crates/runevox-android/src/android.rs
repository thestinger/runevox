//! Implements the Android JNI boundary and bionic allocator page purging for `RuneVox` v8.

mod voice;

/// Android bionic / `hardened_malloc` `M_PURGE` constant (`<malloc.h>`).
const M_PURGE: libc::c_int = -101;
/// Android bionic / Scudo `M_PURGE_ALL` constant (`<malloc.h>`): returns unused allocator pages
/// to the kernel after unloading model weights.
const M_PURGE_ALL: libc::c_int = -104;

unsafe extern "C" {
    fn mallopt(param: libc::c_int, value: libc::c_int) -> libc::c_int;
}

/// Prompts the Android allocator (Scudo `M_PURGE_ALL`, falling back to `M_PURGE` for
/// `GrapheneOS` `hardened_malloc`, which returns `0` for `M_PURGE_ALL`) to return purged pages
/// to the OS after model weights are released.
pub(super) fn purge_allocator() {
    // SAFETY: `mallopt(M_PURGE_ALL | M_PURGE, 0)` are process-wide allocator hints in Android bionic.
    unsafe {
        if mallopt(M_PURGE_ALL, 0) == 0 {
            let _ = mallopt(M_PURGE, 0);
        }
    }
}
