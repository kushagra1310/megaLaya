//! The tensor-core GEMM's building blocks, adapted from an earlier GEMM microbenchmark (f16
//! only). The kernels themselves (`gemm_{shape}_{epilogue}`) are generated in `main.rs` by
//! `gemm!`.
//!
//! `c = a · wᵀ`: `a` is `[m, k]`, `w` `[n, k]`, f16, f32 accumulation. A block computes a
//! BM × BN tile with WR × WC warps (WR warp rows, WC warp columns), each warp a 16·MI × 8·NJ
//! piece, so BM = 16·MI·WR, BN = 8·NJ·WC and the block has 32·WR·WC threads. K is walked in
//! steps of BK = 32 through swizzled shared tiles: with `cp.async` (sm_80 on) in CUTLASS's
//! multistage pipeline, ST − 1 steps in flight from global straight to shared memory; on Turing
//! double-buffered through registers. Shapes: see the host's `gemm::Shape`.
//!
//! Requirements (checked by the host): n is a multiple of BN, k of 32 (and of 32·splits for
//! split-K to be balanced), all rows 16-byte aligned. Rows of `a` past m are read as zeros and
//! never stored.

use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::vector::{F32x4, U32x4};
use cuda_device::{device, ptx_asm, thread};

use crate::prof;

/// K step.
pub const BK: u32 = 32;

/// Element offset of (row, 16-byte chunk) in a swizzled [rows][32] tile: chunk c of row r is
/// stored at chunk c ^ ((r / 2) % 4), so the 8 rows an `ldmatrix` reads hit 8 different 16-byte
/// bank groups.
#[inline(always)]
pub fn swz(row: u32, chunk: u32) -> u32 {
    row * BK + ((chunk ^ ((row >> 1) & 3)) << 3)
}

/// The shared-memory address of `p` (which must point into shared memory).
#[inline(always)]
pub fn saddr(p: *const u16) -> u32 {
    // SAFETY: callers pass pointers into the GEMM's shared tiles.
    unsafe { cvta_generic_to_shared_u32(p as *const u8) }
}

/// Four 8 × 8 b16 matrices from shared memory, in the mma fragment layout: lane l supplies the
/// address of row l % 8 of matrix l / 8.
#[inline(always)]
pub fn ldsm_x4(addr: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: `addr` is a 16-byte aligned shared address of a row inside the tile; all 32 lanes
    // execute this (the GEMM has no divergence before it).
    unsafe {
        ptx_asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") addr);
    }
    [a, b, c, d]
}

/// c += a · b for one 16 × 8 × 16 step: two m16n8k8 on Turing, which has no k16 shape.
#[inline(always)]
pub fn mma(c: &mut [f32; 4], a: &[u32; 4], b0: u32, b1: u32) {
    // SAFETY: register-only; all 32 lanes execute it.
    unsafe {
        #[cfg(feature = "sm_80")]
        ptx_asm!("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};",
            inout("+f") c[0], inout("+f") c[1], inout("+f") c[2], inout("+f") c[3],
            in("r") a[0], in("r") a[1], in("r") a[2], in("r") a[3], in("r") b0, in("r") b1);
        #[cfg(not(feature = "sm_80"))]
        {
            ptx_asm!("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};",
                inout("+f") c[0], inout("+f") c[1], inout("+f") c[2], inout("+f") c[3],
                in("r") a[0], in("r") a[1], in("r") b0);
            ptx_asm!("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};",
                inout("+f") c[0], inout("+f") c[1], inout("+f") c[2], inout("+f") c[3],
                in("r") a[2], in("r") a[3], in("r") b1);
        }
    }
}

/// Two f32 as f16x2 (`lo` in the low half).
#[inline(always)]
pub fn pack(lo: f32, hi: f32) -> u32 {
    let r: u32;
    // SAFETY: register-only.
    unsafe {
        ptx_asm!("{ .reg .f16 l, h; cvt.rn.f16.f32 l, %1; cvt.rn.f16.f32 h, %2; mov.b32 %0, {l, h}; }",
            out("=r") r, in("f") lo, in("f") hi);
    }
    r
}

/// f16x2 as two f32 (low half first).
#[inline(always)]
pub fn unpack(v: u32) -> (f32, f32) {
    let (lo, hi): (f32, f32);
    // SAFETY: register-only.
    unsafe {
        ptx_asm!("{ .reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }",
            out("=f") lo, out("=f") hi, in("r") v);
    }
    (lo, hi)
}

// f32 arithmetic as written: inline PTX, so LLVM can't contract a multiply and an add into an
// fma (or not) depending on the code's layout. ptxas sees the same instructions either way.

/// a·b + c, rounded once (`fma.rn.f32`).
#[inline(always)]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    let r: f32;
    // SAFETY: register-only.
    unsafe { ptx_asm!("fma.rn.f32 %0, %1, %2, %3;", out("=f") r, in("f") a, in("f") b, in("f") c) };
    r
}

/// a·b (`mul.f32`).
#[inline(always)]
pub fn fmul(a: f32, b: f32) -> f32 {
    let r: f32;
    // SAFETY: register-only.
    unsafe { ptx_asm!("mul.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b) };
    r
}

/// −a (`neg.f32`; LLVM would flip the sign bit with an integer xor).
#[inline(always)]
pub fn fneg(a: f32) -> f32 {
    let r: f32;
    // SAFETY: register-only.
    unsafe { ptx_asm!("neg.f32 %0, %1;", out("=f") r, in("f") a) };
    r
}

/// a + b (`add.f32`).
#[inline(always)]
pub fn fadd(a: f32, b: f32) -> f32 {
    let r: f32;
    // SAFETY: register-only.
    unsafe { ptx_asm!("add.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b) };
    r
}

#[inline(always)]
fn ex2(x: f32) -> f32 {
    let r: f32;
    // SAFETY: register-only.
    unsafe { ptx_asm!("ex2.approx.ftz.f32 %0, %1;", out("=f") r, in("f") x) };
    r
}

#[inline(always)]
fn rsqrt(x: f32) -> f32 {
    let r: f32;
    // SAFETY: register-only.
    unsafe { ptx_asm!("rsqrt.approx.f32 %0, %1;", out("=f") r, in("f") x) };
    r
}

/// Butterfly shuffle across the warp.
///
/// # Safety
/// All 32 lanes must call it.
#[inline(always)]
pub unsafe fn shfl_xor(x: f32, mask: u32) -> f32 {
    let r: f32;
    // SAFETY: the caller guarantees the whole warp is here.
    unsafe {
        ptx_asm!("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;", out("=f") r, in("f") x, in("r") mask)
    };
    r
}

/// `*p += x` in global memory, atomically, without a return value.
///
/// # Safety
/// `p` must be a valid, 4-byte aligned global f32.
#[inline(always)]
pub unsafe fn red_add(p: *mut f32, x: f32) {
    // SAFETY: the caller guarantees `p`.
    unsafe { ptx_asm!("red.global.add.f32 [%0], %1;", in("l") p, in("f") x, clobber("memory")) };
}

/// Exact (erf) GELU via Abramowitz & Stegun 7.1.26, as in julia-rs.
#[inline(always)]
pub fn gelu(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.2316419 * x.abs());
    let mut p = 0.5 * 1.061_405_4;
    p = p * t + 0.5 * -1.453_152;
    p = p * t + 0.5 * 1.421_413_7;
    p = p * t + 0.5 * -0.284_496_74;
    p = p * t + 0.5 * 0.254_829_6;
    let q = p * t * ex2(-x * x * (0.5 * core::f32::consts::LOG2_E));
    x * if x >= 0.0 { 1.0 - q } else { q }
}

/// LayerNorm (mean, rstd) of row r from its Σx, Σx² (`stats[2r]`, `stats[2r + 1]`) over k values.
///
/// # Safety
/// `stats` must hold at least 2·(r + 1) values.
#[inline(always)]
pub unsafe fn ln_stats(stats: *const f32, r: u32, k: u32, eps: f32) -> (f32, f32) {
    // SAFETY: the caller guarantees the length.
    let (s, q) = unsafe { (*stats.add(2 * r as usize), *stats.add(2 * r as usize + 1)) };
    let mean = s / k as f32;
    let var = q / k as f32 - mean * mean;
    (mean, rsqrt(if var > 0.0 { var } else { 0.0 } + eps))
}

/// Which output tile (and K split) a block computes: its own grid position in the per-GEMM
/// kernels (`of_block`), or a task index's in the persistent layer kernel.
#[derive(Clone, Copy)]
pub struct Tile {
    /// Column tile (BN output columns) and row tile (BM rows).
    pub bx: u32,
    pub by: u32,
    /// This block's K split, of `splits`.
    pub z: u32,
    pub splits: u32,
    /// Column tiles per row of tiles (n / BN).
    pub tiles_x: u32,
}

impl Tile {
    /// The tile of the launch grid (n/BN, ⌈m/BM⌉, splits) at this block, in grouped order
    /// (CUTLASS's threadblock swizzle, Triton's GROUP_M): blocks run in order of their flat index
    /// (x fastest), which walks GROUP row tiles column by column: row tiles fastest within a
    /// group, then the next column tile. So the blocks resident at once share a few W tiles
    /// (each read from DRAM about once per group, where x-fastest order read all of W once per
    /// row tile: W is bigger than the A500's 2 MB L2) and a few A tiles.
    #[inline(always)]
    pub fn of_block() -> Self {
        const GROUP: u32 = 4;
        let (tx, ty) = (thread::gridDim_x(), thread::gridDim_y());
        let t = thread::blockIdx_y() * tx + thread::blockIdx_x();
        let first = t / (GROUP * tx) * GROUP;
        let rows = if ty - first < GROUP { ty - first } else { GROUP };
        let within = t - first * tx;
        Self {
            bx: within / rows,
            by: first + within % rows,
            z: thread::blockIdx_z(),
            splits: thread::gridDim_z(),
            tiles_x: tx,
        }
    }

    /// Task `t` of a GEMM with `tiles_x` column tiles and `splits` K splits: splits of one tile
    /// are adjacent tasks, so they run at the same time.
    #[inline(always)]
    pub fn of_task(t: u32, tiles_x: u32, splits: u32) -> Self {
        let tile = t / splits;
        Self {
            bx: tile % tiles_x,
            by: tile / tiles_x,
            z: t % splits,
            splits,
            tiles_x,
        }
    }

    /// `of_task` in `of_block`'s grouped order (`tiles_y` row tiles): the tasks running at once
    /// share a few W tiles, which a persistent kernel's grid striding over row-major tasks
    /// would read from DRAM once per row tile. Splits of one tile are adjacent tasks.
    #[inline(always)]
    pub fn of_task_grouped(t: u32, tiles_x: u32, tiles_y: u32, splits: u32) -> Self {
        const GROUP: u32 = 4;
        let tile = t / splits;
        let first = tile / (GROUP * tiles_x) * GROUP;
        let rows = if tiles_y - first < GROUP { tiles_y - first } else { GROUP };
        let within = tile - first * tiles_x;
        Self {
            bx: within / rows,
            by: first + within % rows,
            z: t % splits,
            splits,
            tiles_x,
        }
    }
}

/// This thread's addresses for a tile, computed once per task so that a K step only adds a
/// stride: the global sources of its A and W chunks at k = 0 (an A row past m: bit h of `amask`
/// clear, and `a` itself as the source, read as zeros), the element offsets of those chunks in a
/// shared stage, and the shared byte offsets of the rows its warp's `ldmatrix`es read in a stage
/// (W: [ks][x], A: [ks][i]). A thread has `a_chunks` A chunks and `w_chunks` W chunks (at most
/// 4 each).
#[derive(Clone, Copy)]
pub struct Addrs<const MI: usize> {
    ga: [*const u16; 4],
    gw: [*const u16; 4],
    amask: u32,
    sa: [u32; 4],
    sw: [u32; 4],
    lw: [[u32; 4]; 2],
    la: [[u32; MI]; 2],
}

/// A thread's A chunks per stage for a block of WR × WC warps, MI fragments per warp row
/// (BM·4 chunks over 32·WR·WC threads).
pub const fn a_chunks(mi: usize, wc: u32) -> u32 {
    2 * mi as u32 / wc
}

/// A thread's W chunks per stage (BN·4 chunks over 32·WR·WC threads).
pub const fn w_chunks(nj: usize, wr: u32) -> u32 {
    nj as u32 / wr
}

/// `Addrs` of tile `t` for this thread, in a block of WR × WC warps, each warp a 16·MI × 8·NJ
/// piece: the A tile has BM·4 16-byte chunks (thread tid's are tid + 32·WR·WC·h), the W tile
/// BN·4.
#[device]
pub fn addrs<const MI: usize, const WR: u32, const NJ: usize, const WC: u32>(
    a: *const u16,
    w: *const u16,
    m: u32,
    k: u32,
    t: Tile,
) -> Addrs<MI> {
    let tid = thread::threadIdx_x();
    let nt = 32 * WR * WC;
    let (bm, bn) = (16 * MI as u32 * WR, 8 * NJ as u32 * WC);
    let (lane, warp) = (tid & 31, tid >> 5);
    let (wm, wn) = ((warp / WC) * 16 * MI as u32, (warp % WC) * 8 * NJ as u32);
    let mut d = Addrs::<MI> {
        ga: [a; 4],
        gw: [w; 4],
        amask: 0,
        sa: [0; 4],
        sw: [0; 4],
        lw: [[0; 4]; 2],
        la: [[0; MI]; 2],
    };
    #[unroll]
    for h in 0..4usize {
        if (h as u32) < a_chunks(MI, WC) {
            let ch = tid + h as u32 * nt;
            let ar = t.by * bm + (ch >> 2);
            if ar < m {
                // SAFETY: row ar < m of `a`, chunk column < 32 <= k.
                d.ga[h] = unsafe { a.add(ar as usize * k as usize + (ch & 3) as usize * 8) };
                d.amask |= 1 << h;
            }
            d.sa[h] = swz(ch >> 2, ch & 3);
        }
    }
    #[unroll]
    for h in 0..4usize {
        if (h as u32) < w_chunks(NJ, WR) {
            let ch = tid + h as u32 * nt;
            // SAFETY: row bx·BN + ch/4 < n of `w` (n is a multiple of BN).
            d.gw[h] = unsafe { w.add((t.bx * bn + (ch >> 2)) as usize * k as usize + (ch & 3) as usize * 8) };
            d.sw[h] = swz(ch >> 2, ch & 3);
        }
    }
    #[unroll]
    for ks in 0..2usize {
        let nrow = (lane & 7) + ((lane >> 4) << 3);
        let kc = ks as u32 * 2 + ((lane >> 3) & 1);
        #[unroll]
        for x in 0..4usize {
            if x < NJ / 2 {
                d.lw[ks][x] = 2 * swz(wn + 16 * x as u32 + nrow, kc);
            }
        }
        #[unroll]
        for i in 0..MI {
            d.la[ks][i] = 2 * swz(wm + i as u32 * 16 + (lane & 15), ks as u32 * 2 + (lane >> 4));
        }
    }
    d
}

/// One BK-deep step of this warp's 16·MI × 8·NJ piece, from the shared stage at shared
/// addresses `a_s` (A tile) and `w_s` (W tile).
#[device]
pub fn compute<const MI: usize, const NJ: usize>(
    acc: &mut [[[f32; 4]; NJ]; MI],
    a_s: u32,
    w_s: u32,
    d: &Addrs<MI>,
) {
    #[unroll]
    for ks in 0..2usize {
        let f = load_frag::<MI, NJ>(a_s, w_s, d, ks);
        mma_frag::<MI, NJ>(acc, &f);
    }
}

/// One k16 half (`ks`) of a stage's fragments for this warp: MI A fragments and NJ / 2 W
/// fragment pairs (b[x] holds columns 16x..16x+15).
#[derive(Clone, Copy)]
pub struct Frag<const MI: usize> {
    a: [[u32; 4]; MI],
    b: [[u32; 4]; 4],
}

/// Loads half `ks` of the stage at shared addresses `a_s`, `w_s` (as `compute`).
#[device]
pub fn load_frag<const MI: usize, const NJ: usize>(a_s: u32, w_s: u32, d: &Addrs<MI>, ks: usize) -> Frag<MI> {
    let mut f = Frag { a: [[0u32; 4]; MI], b: [[0u32; 4]; 4] };
    #[unroll]
    for x in 0..4usize {
        if x < NJ / 2 {
            f.b[x] = ldsm_x4(w_s + d.lw[ks][x]);
        }
    }
    #[unroll]
    for i in 0..MI {
        f.a[i] = ldsm_x4(a_s + d.la[ks][i]);
    }
    f
}

/// The MI × NJ MMAs of one loaded half.
#[device]
pub fn mma_frag<const MI: usize, const NJ: usize>(acc: &mut [[[f32; 4]; NJ]; MI], f: &Frag<MI>) {
    #[unroll]
    for i in 0..MI {
        #[unroll]
        for j in 0..NJ {
            mma(&mut acc[i][j], &f.a[i], f.b[j >> 1][(j & 1) * 2], f.b[j >> 1][(j & 1) * 2 + 1]);
        }
    }
}

/// This thread's A and W chunks of the K step starting at column k0 into v[..4] and v[4..]
/// (the register path, for GPUs without `cp.async`).
#[device]
pub fn load_regs<const MI: usize>(d: &Addrs<MI>, k0: u32, ac: u32, wch: u32) -> [U32x4; 8] {
    let mut v = [U32x4([0; 4]); 8];
    #[unroll]
    for h in 0..4usize {
        if (h as u32) < ac && (d.amask >> h) & 1 != 0 {
            // SAFETY: Addrs's row, column k0 + chunk < k; 16-byte aligned (k and the columns are
            // multiples of 8, and the host passes 16-byte aligned buffers).
            v[h] = unsafe { *(d.ga[h].add(k0 as usize) as *const U32x4) };
        }
    }
    #[unroll]
    for h in 0..4usize {
        if (h as u32) < wch {
            // SAFETY: as for A.
            v[4 + h] = unsafe { *(d.gw[h].add(k0 as usize) as *const U32x4) };
        }
    }
    v
}

/// The chunks `load_regs` loaded, into the swizzled shared tiles of a stage.
#[device]
pub fn store_regs<const MI: usize>(v: &[U32x4; 8], a_s: *mut u16, w_s: *mut u16, d: &Addrs<MI>, ac: u32, wch: u32) {
    #[unroll]
    for h in 0..4usize {
        if (h as u32) < ac {
            // SAFETY: chunk offset inside the A tile; each thread writes its own chunks.
            unsafe { *(a_s.add(d.sa[h] as usize) as *mut U32x4) = v[h] };
        }
    }
    #[unroll]
    for h in 0..4usize {
        if (h as u32) < wch {
            // SAFETY: chunk offset inside the W tile; each thread writes its own chunks.
            unsafe { *(w_s.add(d.sw[h] as usize) as *mut U32x4) = v[4 + h] };
        }
    }
}

/// 16 bytes from global `src` to shared `dst` without going through registers, cached in L1
/// too (`cp.async.ca`: the A tile, which the blocks of a row of tiles on one SM share); `bytes`
/// = 0 writes zeros instead (nothing is read).
#[cfg(feature = "sm_80")]
#[inline(always)]
fn cp_async16_ca(dst: u32, src: *const u16, bytes: u32) {
    // SAFETY: the callers pass a 16-byte aligned shared address inside the stage and a 16-byte
    // aligned global address inside the buffer (only read when bytes = 16).
    unsafe {
        ptx_asm!("cp.async.ca.shared.global [%0], [%1], 16, %2;",
            in("r") dst, in("l") src, in("r") bytes, clobber("memory"));
    }
}

/// `cp_async16_ca`, cached in L2 only (`cp.async.cg`: the W tile, which no other block on the
/// SM reads at the same time), all 16 bytes.
#[cfg(feature = "sm_80")]
#[inline(always)]
fn cp_async16_cg(dst: u32, src: *const u16) {
    // SAFETY: as cp_async16_ca.
    unsafe {
        ptx_asm!("cp.async.cg.shared.global [%0], [%1], 16;",
            in("r") dst, in("l") src, clobber("memory"));
    }
}

/// Closes this thread's group of `cp.async`s.
#[cfg(feature = "sm_80")]
#[inline(always)]
fn cp_commit() {
    // SAFETY: no operands.
    unsafe { ptx_asm!("cp.async.commit_group;", clobber("memory")) };
}

/// Waits until at most `n` (0–2) of this thread's newest `cp.async` groups are still pending.
#[cfg(feature = "sm_80")]
#[inline(always)]
fn cp_wait(n: u32) {
    // SAFETY: no operands. (wait_group takes an immediate: n is a constant after inlining.)
    unsafe {
        match n {
            0 => ptx_asm!("cp.async.wait_group 0;", clobber("memory")),
            1 => ptx_asm!("cp.async.wait_group 1;", clobber("memory")),
            2 => ptx_asm!("cp.async.wait_group 2;", clobber("memory")),
            _ => ptx_asm!("cp.async.wait_group 3;", clobber("memory")),
        }
    }
}

/// Issues this thread's `cp.async`s of the K step starting at column k0 into the stage at shared
/// addresses `a_st`, `w_st` (A rows past m: zeros).
#[cfg(feature = "sm_80")]
#[device]
pub fn issue<const MI: usize>(d: &Addrs<MI>, k0: u32, a_st: u32, w_st: u32, ac: u32, wch: u32) {
    #[unroll]
    for h in 0..4usize {
        if (h as u32) < ac {
            let ok = (d.amask >> h) & 1 != 0;
            // SAFETY: Addrs's row, column k0 + chunk < k (or `a` itself, not read).
            let src = if ok { unsafe { d.ga[h].add(k0 as usize) } } else { d.ga[h] };
            cp_async16_ca(a_st + 2 * d.sa[h], src, if ok { 16 } else { 0 });
        }
    }
    #[unroll]
    for h in 0..4usize {
        if (h as u32) < wch {
            // SAFETY: as for A.
            cp_async16_cg(w_st + 2 * d.sw[h], unsafe { d.gw[h].add(k0 as usize) });
        }
    }
}

/// Tile `t`'s K-step range [kt0, kt1) under split-K.
#[inline(always)]
pub fn k_range(k: u32, t: Tile) -> (u32, u32) {
    let nk = k / BK;
    (t.z * nk / t.splits, (t.z + 1) * nk / t.splits)
}

/// Shared memory (u16 elements) `mainloop` needs for a BM × BN tile in `stages` stages: the
/// stages of the BM × 32 A tile, then those of the BN × 32 W tile. Without `cp.async` (Turing)
/// the main loop has two stages whatever `stages` says.
pub const fn smem_halves(bm: usize, bn: usize, stages: usize) -> usize {
    let stages = if cfg!(feature = "sm_80") { stages } else { 2 };
    stages * (bm + bn) * BK as usize
}

/// The main loop for tile `t` of a block of WR × WC warps (each a 16·MI × 8·NJ piece), through
/// the shared buffer `smem` (at least `smem_halves(BM, BN, ST)` u16, 16-byte aligned), whose
/// stages are free again (no `cp.async` pending, every thread past its last read) when it
/// returns. Not #[device]: LLVM must inline it, or the accumulator goes through local memory.
/// `tp`: the task's profile words (prof::task_words), or null.
///
/// With `cp.async` (sm_80 on), CUTLASS's multistage pipeline: ST − 1 K steps in flight, straight
/// from global to shared memory, and its fragment double buffering: at each step, load the
/// stage's second k16 half, issue the step ST − 1 ahead into the stage computed last step, MMA the
/// first half (loaded last step), wait for the next stage and pass the step's one barrier, load
/// that stage's first half, MMA the second half.
/// Without, the register-prefetch loop: the next step's chunks are loaded into registers while
/// the current one computes, then stored into the other of two stages.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn mainloop<const MI: usize, const WR: u32, const NJ: usize, const WC: u32, const ST: u32>(
    acc: &mut [[[f32; 4]; NJ]; MI],
    a: *const u16,
    w: *const u16,
    m: u32,
    k: u32,
    t: Tile,
    smem: *mut u16,
    tp: *mut u64,
) {
    let (ac, wch) = (a_chunks(MI, WC), w_chunks(NJ, WR));
    let astage = 16 * MI * WR as usize * BK as usize;
    let wstage = 8 * NJ * WC as usize * BK as usize;
    let d = addrs::<MI, WR, NJ, WC>(a, w, m, k, t);
    let (kt0, kt1) = k_range(k, t);
    #[cfg(feature = "sm_80")]
    {
        // SAFETY: the A stages, then the W stages, inside `smem` (the caller's size).
        let (a_sh, w_sh) = (saddr(smem), saddr(unsafe { smem.add(ST as usize * astage) }));
        let (ab, wb) = (2 * astage as u32, 2 * wstage as u32);
        let mut s = 0;
        while s < ST - 1 {
            if kt0 + s < kt1 {
                issue::<MI>(&d, (kt0 + s) * BK, a_sh + s * ab, w_sh + s * wb, ac, wch);
            }
            cp_commit();
            s += 1;
        }
        // SAFETY: tp is null or task_words's (the caller's).
        unsafe { prof::task_part(tp, prof::PROLOGUE) };
        let (mut rd, mut wr) = (0u32, ST - 1);
        cp_wait(ST - 2);
        thread::sync_threads();
        let mut f0 = load_frag::<MI, NJ>(a_sh, w_sh, &d, 0);
        let mut kt = kt0;
        while kt < kt1 {
            // Stage rd's second half; then every read of stage rd is done (the first half came
            // before the last barrier), and the stage read last step is free since that barrier.
            let f1 = load_frag::<MI, NJ>(a_sh + rd * ab, w_sh + rd * wb, &d, 1);
            if kt + ST - 1 < kt1 {
                issue::<MI>(&d, (kt + ST - 1) * BK, a_sh + wr * ab, w_sh + wr * wb, ac, wch);
            }
            cp_commit();
            mma_frag::<MI, NJ>(acc, &f0);
            // The next stage's wait and barrier overlap the MMAs above; its first half is loaded
            // while the second half of this one computes. (Past the last step this reads a stale
            // stage, unused.)
            cp_wait(ST - 2);
            thread::sync_threads();
            rd = if rd + 1 == ST { 0 } else { rd + 1 };
            wr = if wr + 1 == ST { 0 } else { wr + 1 };
            f0 = load_frag::<MI, NJ>(a_sh + rd * ab, w_sh + rd * wb, &d, 0);
            mma_frag::<MI, NJ>(acc, &f1);
            kt += 1;
        }
        cp_wait(0);
        thread::sync_threads();
    }
    #[cfg(not(feature = "sm_80"))]
    {
        // SAFETY: the A stages, then the W stages, inside `smem` (the caller's size).
        let (a_s, w_s) = (smem, unsafe { smem.add(2 * astage) });
        let (a_sh, w_sh) = (saddr(a_s), saddr(w_s));
        let mut v = load_regs::<MI>(&d, kt0 * BK, ac, wch);
        store_regs::<MI>(&v, a_s, w_s, &d, ac, wch);
        thread::sync_threads();
        // SAFETY: tp is null or task_words's (the caller's).
        unsafe { prof::task_part(tp, prof::PROLOGUE) };
        let mut kt = kt0;
        while kt < kt1 {
            if kt + 1 < kt1 {
                v = load_regs::<MI>(&d, (kt + 1) * BK, ac, wch);
            }
            let cur = (kt - kt0) & 1;
            compute::<MI, NJ>(acc, a_sh + cur * astage as u32 * 2, w_sh + cur * wstage as u32 * 2, &d);
            if kt + 1 < kt1 {
                let nxt = (1 - cur) as usize;
                // The other stage: nobody reads it this step (the barrier below ends the step).
                // SAFETY: stage `nxt` of the two-stage buffers.
                store_regs::<MI>(&v, unsafe { a_s.add(nxt * astage) }, unsafe { w_s.add(nxt * wstage) }, &d, ac, wch);
            }
            thread::sync_threads();
            kt += 1;
        }
    }
}

/// Split-K reduction. Every block writes its f32 partial tile to `ws`; the last block of a tile to
/// arrive (counted in `counters`, which it resets to 0) sums all partials in split order, so the
/// result doesn't depend on arrival order. Returns whether this block holds the full sums and
/// runs the epilogue.
///
/// # Safety
/// With more than one split, `ws` must hold BM·BN floats per (tile, split) and `counters` one
/// zeroed u32 per tile; `last` is one u32 of shared memory.
#[device]
pub unsafe fn split_reduce<const MI: usize, const WR: u32, const NJ: usize, const WC: u32>(
    acc: &mut [[[f32; 4]; NJ]; MI],
    ws: *mut f32,
    counters: *mut u32,
    t: Tile,
    last: *mut u32,
) -> bool {
    let splits = t.splits;
    if splits == 1 {
        return true;
    }
    let (tid, nt) = (thread::threadIdx_x(), (32 * WR * WC) as usize);
    let tile = t.by * t.tiles_x + t.bx;
    // Partial of split z: [MI·NJ fragments][32·WR·WC threads] of F32x4 (BM × BN floats), so the
    // stores coalesce.
    let part = |z: u32| unsafe {
        ws.add((tile * splits + z) as usize * 4 * MI * NJ * nt) as *mut F32x4
    };
    let mine = part(t.z);
    #[unroll]
    for i in 0..MI {
        #[unroll]
        for j in 0..NJ {
            unsafe { *mine.add((i * NJ + j) * nt + tid as usize) = F32x4(acc[i][j]) };
        }
    }
    unsafe { ptx_asm!("membar.gl;", clobber("memory")) };
    thread::sync_threads();
    if tid == 0 {
        let old: u32;
        unsafe {
            ptx_asm!("atom.global.add.u32 %0, [%1], 1;", out("=r") old, in("l") counters.add(tile as usize), clobber("memory"));
            let is_last = old == splits - 1;
            if is_last {
                *counters.add(tile as usize) = 0;
            }
            *last = is_last as u32;
        }
    }
    thread::sync_threads();
    if unsafe { *last } == 0 {
        return false;
    }
    unsafe { ptx_asm!("membar.gl;", clobber("memory")) };
    *acc = [[[0f32; 4]; NJ]; MI];
    let mut z = 0;
    while z < splits {
        let p = part(z) as *const f32;
        #[unroll]
        for i in 0..MI {
            #[unroll]
            for j in 0..NJ {
                let (x, y, u, v): (f32, f32, f32, f32);
                // .cg: from L2, not a stale L1 line (other blocks wrote these).
                unsafe {
                    ptx_asm!("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];",
                        out("=f") x, out("=f") y, out("=f") u, out("=f") v,
                        in("l") p.add(((i * NJ + j) * nt + tid as usize) * 4));
                }
                let c = &mut acc[i][j];
                c[0] += x;
                c[1] += y;
                c[2] += u;
                c[3] += v;
            }
        }
        z += 1;
    }
    true
}

/// A barrier across the whole grid, the `target`-th arrival count of `bar`: every block adds 1
/// and waits until the count reaches `target` (the caller's running total, so the counter never
/// resets; compared with wrap-around). As cooperative groups' grid sync: fences on both sides, so
/// everything written before is visible to every block after, through ordinary loads.
///
/// # Safety
/// Every thread of every block must call it the same number of times, and all blocks must be
/// resident at once (a cooperative launch); `bar` is a u32 in global memory.
#[inline(always)]
pub unsafe fn grid_sync(bar: *mut u32, target: u32) {
    thread::sync_threads();
    if thread::threadIdx_x() == 0 {
        // SAFETY: the caller guarantees `bar`.
        unsafe {
            ptx_asm!("fence.acq_rel.gpu;", clobber("memory"));
            ptx_asm!("red.release.gpu.global.add.u32 [%0], 1;", in("l") bar, clobber("memory"));
            let mut seen: u32;
            loop {
                ptx_asm!("ld.acquire.gpu.global.u32 %0, [%1];", out("=r") seen, in("l") bar, clobber("memory"));
                if seen.wrapping_sub(target) as i32 >= 0 {
                    break;
                }
                // GLiDE's builds: back off between polls, so the waiting blocks don't keep L2
                // busy (power a capped laptop GPU then takes from the clock).
                #[cfg(feature = "glide")]
                ptx_asm!("nanosleep.u32 100;", clobber("memory"));
            }
            ptx_asm!("fence.acq_rel.gpu;", clobber("memory"));
        }
    }
    thread::sync_threads();
}

/// `grid_sync` with one fence on each side instead of two: the arrival is a release
/// reduction (it orders the block's earlier writes, made visible to thread 0 by the block
/// barrier, before it), the spin reads are relaxed, and one acquire fence after the last of
/// them orders everything after the barrier behind the other blocks' arrivals.
///
/// # Safety
/// As `grid_sync`.
#[inline(always)]
pub unsafe fn grid_sync_lean(bar: *mut u32, target: u32) {
    thread::sync_threads();
    if thread::threadIdx_x() == 0 {
        // SAFETY: the caller guarantees `bar`.
        unsafe {
            ptx_asm!("red.release.gpu.global.add.u32 [%0], 1;", in("l") bar, clobber("memory"));
            let mut seen: u32;
            loop {
                ptx_asm!("ld.relaxed.gpu.global.u32 %0, [%1];", out("=r") seen, in("l") bar, clobber("memory"));
                if seen.wrapping_sub(target) as i32 >= 0 {
                    break;
                }
                // GLiDE's builds: back off between polls, so the waiting blocks don't keep L2
                // busy (power a capped laptop GPU then takes from the clock).
                #[cfg(feature = "glide")]
                ptx_asm!("nanosleep.u32 100;", clobber("memory"));
            }
            ptx_asm!("fence.acq_rel.gpu;", clobber("memory"));
        }
    }
    thread::sync_threads();
}
