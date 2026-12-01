//! Bounded, generation-checked opaque handle tables with slot reuse and non-wrapping ABA protection.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::NativeError;

/// Maximum generation value packed into the upper 48 bits of an opaque 64-bit handle.
const MAX_GENERATION: u64 = (1_u64 << 48) - 1;
/// Maximum number of slots representable in the lower 16 bits of an opaque handle.
const MAX_SLOT_COUNT: usize = (u16::MAX as usize) + 1;

/// Global monotonic non-zero 48-bit generation counter shared across all engine and voice tables
/// so tokens from different instances or earlier generations never collide or wrap around.
static NEXT_GEN: AtomicU64 = AtomicU64::new(1);

/// Allocates the next non-zero 48-bit generation identifier, failing closed instead of wrapping.
fn allocate_generation_from(counter: &AtomicU64, label: &str) -> Result<u64, NativeError> {
    loop {
        let current = counter.load(Ordering::Relaxed);
        if current == 0 || current > MAX_GENERATION {
            return Err(NativeError::new(format!(
                "{label} handle generations exhausted"
            )));
        }
        if counter
            .compare_exchange_weak(current, current + 1, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return Ok(current);
        }
    }
}

/// Encodes `(idx, generation)` into a non-zero signed 64-bit opaque handle (`[gen:48 | idx:16]`).
fn encode_handle(idx: usize, generation: u64, label: &str) -> Result<i64, NativeError> {
    let idx_u16 = u16::try_from(idx).map_err(|_| NativeError::new(format!("{label} table full")))?;
    let packed = (generation << 16) | u64::from(idx_u16);
    Ok(packed.cast_signed())
}

/// Decodes a non-zero opaque handle into `(slot_index, generation)`.
pub(crate) fn decode_handle(handle: i64, label: &str) -> Result<(usize, u64), NativeError> {
    if handle == 0 {
        return Err(NativeError::new(format!("closed {label} handle")));
    }
    let packed = handle.cast_unsigned();
    let generation = packed >> 16;
    let idx = usize::from((packed & 0xFFFF) as u16);
    if generation == 0 || generation > MAX_GENERATION {
        return Err(NativeError::new(format!("invalid {label} handle")));
    }
    Ok((idx, generation))
}

/// Bounded generation-checked slot table with slot reuse and optional in-flight reservations.
pub(crate) struct HandleTable<T> {
    label: &'static str,
    max_entries: usize,
    slots: Vec<Option<(u64, T)>>,
    live_count: usize,
    reserved_count: usize,
    closed: bool,
}

impl<T> HandleTable<T> {
    /// Creates an empty handle table bounded to at most `max_entries` live + reserved entries.
    pub(crate) const fn new(label: &'static str, max_entries: usize) -> Self {
        let bounded = if max_entries > MAX_SLOT_COUNT {
            MAX_SLOT_COUNT
        } else {
            max_entries
        };
        Self {
            label,
            max_entries: bounded,
            slots: Vec::new(),
            live_count: 0,
            reserved_count: 0,
            closed: false,
        }
    }

    /// Returns the number of live handles currently stored.
    #[cfg(test)]
    pub(crate) const fn len(&self) -> usize {
        self.live_count
    }

    /// Reserves capacity for one future `commit_reserved` call without holding any payload yet.
    pub(crate) fn reserve(&mut self) -> Result<(), NativeError> {
        if self.closed {
            return Err(NativeError::new(format!("{} is closed", self.label)));
        }
        if self.live_count.saturating_add(self.reserved_count) >= self.max_entries {
            return Err(NativeError::new(format!(
                "{} limit ({}) reached",
                self.label, self.max_entries
            )));
        }
        self.reserved_count += 1;
        Ok(())
    }

    /// Releases a previously acquired reservation (for example on preparation failure).
    pub(crate) const fn cancel_reservation(&mut self) {
        self.reserved_count = self.reserved_count.saturating_sub(1);
    }

    /// Commits a value into a previously reserved slot and returns its non-zero opaque handle.
    pub(crate) fn commit_reserved(&mut self, value: T) -> Result<i64, NativeError> {
        self.reserved_count = self.reserved_count.saturating_sub(1);
        if self.closed {
            return Err(NativeError::new(format!("{} is closed", self.label)));
        }
        self.insert_unchecked(value)
    }

    /// Inserts a value directly if capacity allows and returns its non-zero opaque handle.
    #[cfg(test)]
    pub(crate) fn insert(&mut self, value: T) -> Result<i64, NativeError> {
        if self.closed {
            return Err(NativeError::new(format!("{} is closed", self.label)));
        }
        if self.live_count.saturating_add(self.reserved_count) >= self.max_entries {
            return Err(NativeError::new(format!(
                "{} limit ({}) reached",
                self.label, self.max_entries
            )));
        }
        self.insert_unchecked(value)
    }

    fn insert_unchecked(&mut self, value: T) -> Result<i64, NativeError> {
        let generation = allocate_generation_from(&NEXT_GEN, self.label)?;
        let idx = if let Some(pos) = self.slots.iter().position(Option::is_none) {
            self.slots[pos] = Some((generation, value));
            pos
        } else {
            let pos = self.slots.len();
            self.slots.push(Some((generation, value)));
            pos
        };
        let handle = encode_handle(idx, generation, self.label)?;
        self.live_count += 1;
        Ok(handle)
    }

    /// Looks up a live entry by opaque handle, verifying both index and generation.
    pub(crate) fn get(&self, handle: i64) -> Result<&T, NativeError> {
        let (idx, generation) = decode_handle(handle, self.label)?;
        match self.slots.get(idx).and_then(Option::as_ref) {
            Some((slot_gen, value)) if *slot_gen == generation => Ok(value),
            _ => Err(NativeError::new(format!(
                "closed or invalid {} handle",
                self.label
            ))),
        }
    }

    /// Removes a live entry if its index and generation still match.
    pub(crate) fn remove(&mut self, handle: i64) -> Result<Option<T>, NativeError> {
        let (idx, generation) = decode_handle(handle, self.label)?;
        if let Some(slot) = self.slots.get_mut(idx)
            && slot
                .as_ref()
                .is_some_and(|(slot_gen, _)| *slot_gen == generation)
        {
            self.live_count = self.live_count.saturating_sub(1);
            return Ok(slot.take().map(|(_, value)| value));
        }
        Ok(None)
    }

    /// Marks the table permanently closed and drains all live values so the caller can drop them
    /// outside the table lock.
    pub(crate) fn close_and_drain(&mut self) -> Vec<T> {
        self.closed = true;
        self.live_count = 0;
        let mut drained = Vec::with_capacity(self.slots.len());
        for slot in &mut self.slots {
            if let Some((_, value)) = slot.take() {
                drained.push(value);
            }
        }
        drained
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handle_table_enforces_aba_safety_cap_and_slot_reuse() {
        let mut table = HandleTable::new("test", 2);
        let h1 = table.insert(10_u32).expect("insert 1");
        let h2 = table.insert(20_u32).expect("insert 2");
        assert_ne!(h1, 0);
        assert_ne!(h2, 0);
        assert_ne!(h1, h2);
        assert_eq!(table.len(), 2);
        assert!(table.insert(30_u32).is_err());

        // Remove h1 and reuse its slot: old handle h1 must fail ABA check.
        assert_eq!(table.remove(h1).expect("remove h1"), Some(10));
        assert_eq!(table.remove(h1).expect("double remove h1"), None);
        let h3 = table.insert(30_u32).expect("insert 3");
        assert_ne!(h3, h1);
        assert!(table.get(h1).is_err());
        assert_eq!(*table.get(h3).expect("get h3"), 30);
        assert_eq!(*table.get(h2).expect("get h2"), 20);
        assert!(table.get(0).is_err());
        assert!(table.get(1).is_err()); // zero generation rejected
    }

    #[test]
    fn handle_table_reservations_count_against_cap_and_reject_after_close() {
        let mut table = HandleTable::new("voice", 2);
        table.reserve().expect("res 1");
        table.reserve().expect("res 2");
        assert!(table.reserve().is_err());
        assert!(table.insert(1_u32).is_err());

        table.cancel_reservation();
        let h = table.commit_reserved(42_u32).expect("commit 1");
        assert_eq!(*table.get(h).expect("get"), 42);
        assert_eq!(table.len(), 1);

        // Reservation followed by close must fail on commit.
        table.reserve().expect("res 3");
        let drained = table.close_and_drain();
        assert_eq!(drained, vec![42]);
        assert!(table.commit_reserved(99_u32).is_err());
        assert!(table.reserve().is_err());
        assert!(table.get(h).is_err());
    }

    #[test]
    fn handle_generation_fails_closed_at_48bit_ceiling_instead_of_wrapping() {
        let near_max = AtomicU64::new(MAX_GENERATION);
        assert_eq!(
            allocate_generation_from(&near_max, "voice").expect("last valid gen"),
            MAX_GENERATION
        );
        assert!(allocate_generation_from(&near_max, "voice").is_err());
        assert!(allocate_generation_from(&near_max, "voice").is_err());
    }
}
