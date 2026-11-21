//! Timestamps for profiling the layer kernel (`--time`): thread 0 of each block writes, at
//! each phase's start and end, the GPU-wide `%globaltimer` (ns, comparable across SMs, but
//! updated only every ~µs on some GPUs) and its SM's `%clock64` (cycles, exact, but per SM), and
//! the SM it runs on.
//!
//! A block's record is PROF_WORDS u64 at `prof + blockIdx.x · PROF_WORDS`: words 0..5 the
//! `%smid` during phase p, words 8 + 2s and 9 + 2s the (globaltimer, clock64) of stamp s:
//! s = 2p is phase p's start (after the barrier before it), s = 2p + 1 its end (after the
//! block's last task, before the barrier after it).
//!
//! Words 32 + 8g .. 40 + 8g: the block's GEMM tasks in GEMM phase g (0..4: qkv, wo, wi,
//! wo_mlp), split into parts by `task_start` / `task_part` (clock64 cycles, summed over the
//! tasks): word 0 the tasks, words PROLOGUE..=EPILOGUE each part's cycles, word 5 the tasks
//! that ran the epilogue (a split-K tile's last split), word 6 the clock at the last stamp,
//! word 7 whether the last task's epilogue is still running.

use cuda_device::{ptx_asm, thread};

/// u64 words per block.
pub const PROF_WORDS: usize = 64;

/// The parts of a GEMM task: its first stage loaded and stored (to the first barrier), the
/// K loop, the split-K reduction (writing the partial, and summing them in the last split), the
/// epilogue. Word offsets in the task words.
pub const PROLOGUE: u32 = 1;
pub const KLOOP: u32 = 2;
pub const REDUCE: u32 = 3;
pub const EPILOGUE: u32 = 4;

#[inline(always)]
fn clock() -> u64 {
    let ck: u64;
    // SAFETY: a register-only read; the memory clobber keeps it in place relative to the
    // task's loads and stores.
    unsafe { ptx_asm!("mov.u64 %0, %%clock64;", out("=l") ck, clobber("memory")) };
    ck
}

/// This block's task words for GEMM phase `g` (0..4), or null when `prof` is.
///
/// # Safety
/// As `stamp`; g < 4.
#[inline(always)]
pub unsafe fn task_words(prof: *mut u64, g: u32) -> *mut u64 {
    if prof.is_null() {
        return prof;
    }
    let rec = thread::blockIdx_x() as usize * PROF_WORDS;
    // SAFETY: 32 + 8·g + 8 ≤ PROF_WORDS: inside this block's record (the caller's size).
    unsafe { prof.add(rec + 32 + 8 * g as usize) }
}

/// Thread 0: the last task's epilogue, if it ran one, ends now.
///
/// # Safety
/// `t` is `task_words`'s, not null.
#[inline(always)]
unsafe fn flush(t: *mut u64, now: u64) {
    // SAFETY: the caller's 8 words, written by thread 0 of this block only.
    unsafe {
        if *t.add(7) != 0 {
            *t.add(EPILOGUE as usize) += now - *t.add(6);
            *t.add(5) += 1;
            *t.add(7) = 0;
        }
    }
}

/// A GEMM task starts, if `t` (`task_words`) isn't null: after a block barrier (so that the
/// previous task's epilogue is the whole block's), thread 0 ends that epilogue, counts this task
/// and notes the clock.
///
/// # Safety
/// `t` is null or `task_words`'s; every thread of the block must call it (it may contain
/// `bar.sync`).
#[inline(always)]
pub unsafe fn task_start(t: *mut u64) {
    if !t.is_null() {
        thread::sync_threads();
        if thread::threadIdx_x() == 0 {
            let now = clock();
            // SAFETY: as in flush.
            unsafe {
                flush(t, now);
                *t += 1;
                *t.add(6) = now;
            }
        }
    }
}

/// Part `part` of the task ends (at a block barrier, for the whole block's time): thread 0 adds
/// the cycles since the last stamp to its word, if `t` isn't null.
///
/// # Safety
/// As `task_start`, but no barrier; PROLOGUE ≤ part < EPILOGUE.
#[inline(always)]
pub unsafe fn task_part(t: *mut u64, part: u32) {
    if !t.is_null() && thread::threadIdx_x() == 0 {
        let now = clock();
        // SAFETY: as in flush.
        unsafe {
            *t.add(part as usize) += now - *t.add(6);
            *t.add(6) = now;
        }
    }
}

/// The split-K reduction ends; `full`: the epilogue follows (it ends at the next `task_start` or
/// `task_flush`).
///
/// # Safety
/// As `task_part`.
#[inline(always)]
pub unsafe fn task_reduced(t: *mut u64, full: bool) {
    // SAFETY: the caller's guarantees.
    unsafe { task_part(t, REDUCE) };
    if !t.is_null() && thread::threadIdx_x() == 0 {
        // SAFETY: as in flush.
        unsafe { *t.add(7) = full as u64 };
    }
}

/// The phase's tasks are over: ends the last one's epilogue (after a block barrier), if `t`
/// isn't null.
///
/// # Safety
/// As `task_start`.
#[inline(always)]
pub unsafe fn task_flush(t: *mut u64) {
    if !t.is_null() {
        thread::sync_threads();
        if thread::threadIdx_x() == 0 {
            // SAFETY: as in flush.
            unsafe { flush(t, clock()) };
        }
    }
}

#[inline(always)]
fn write(prof: *mut u64, slot: u32) {
    let (gt, ck): (u64, u64);
    // SAFETY: register-only reads; the memory clobber keeps them in place relative to the
    // phase's loads and stores.
    unsafe {
        ptx_asm!("mov.u64 %0, %%globaltimer;", out("=l") gt, clobber("memory"));
        ptx_asm!("mov.u64 %0, %%clock64;", out("=l") ck, clobber("memory"));
    }
    let rec = thread::blockIdx_x() as usize * PROF_WORDS;
    // SAFETY: the caller guarantees PROF_WORDS words per block; slot < 10, so words
    // 8 + 2·slot + 1 < PROF_WORDS. Only thread 0 of this block writes its record.
    unsafe {
        *prof.add(rec + 8 + 2 * slot as usize) = gt;
        *prof.add(rec + 9 + 2 * slot as usize) = ck;
    }
}

/// Stamp `slot` (and the SM, as phase `phase`'s) by thread 0, if `prof` isn't null. Every thread
/// may call it; no barrier.
///
/// # Safety
/// `prof` is null or holds PROF_WORDS u64 per block of the grid; phase < 5, slot < 10.
#[inline(always)]
pub unsafe fn stamp(prof: *mut u64, phase: u32, slot: u32) {
    if !prof.is_null() && thread::threadIdx_x() == 0 {
        write(prof, slot);
        let rec = thread::blockIdx_x() as usize * PROF_WORDS;
        // SAFETY: phase < 5 < PROF_WORDS, inside this block's record (the caller's size).
        unsafe { *prof.add(rec + phase as usize) = thread::smid() as u64 };
    }
}

/// Phase `phase`'s end stamp, once every thread of the block is done with it (a block barrier,
/// only when profiling).
///
/// # Safety
/// As `stamp`; and every thread of the block must call it (it may contain `bar.sync`).
#[inline(always)]
pub unsafe fn stamp_end(prof: *mut u64, phase: u32) {
    if !prof.is_null() {
        thread::sync_threads();
        if thread::threadIdx_x() == 0 {
            write(prof, 2 * phase + 1);
        }
    }
}
