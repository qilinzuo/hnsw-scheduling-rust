//! Research-only hints for already collected, live vector slices.
pub(crate) const SUPPORTED: bool = cfg!(any(target_arch = "aarch64", target_arch = "x86_64"));

#[inline]
pub(crate) fn read_start(vector: &[f32]) {
    if vector.is_empty() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the address belongs to this live nonempty immutable slice. PRFM
    // is a read hint, writes no program memory, and changes no stack or flags.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{address}]", address = in(reg) vector.as_ptr(),
            options(readonly, nostack, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: same valid-slice constraint; x86-64 supplies PREFETCHT0. No
    // registers, program memory, stack or flags are modified by this hint.
    unsafe {
        core::arch::asm!("prefetcht0 [{address}]", address = in(reg) vector.as_ptr(),
            options(readonly, nostack, preserves_flags));
    }
}
