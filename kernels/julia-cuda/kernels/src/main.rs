//! Julia-1's GPU kernels (cuda-oxide). `make` (../Makefile) compiles them to
//! ../ptx/sm_XX/kernels.ptx, which the host crate (..) embeds and loads with cudarc.

#![feature(f16)]

use cuda_device::vector::{F32x4, U16x4};
use cuda_device::{kernel, thread};
use cuda_host::cuda_module;

mod attn;
mod gemm;
mod helpers;
mod prof;

// Embedding constants
/// Hidden size of the model (`attn::D`: 384 for Julia-1, 1024 with the `glide` feature)
const D: usize = attn::D;
/// D / 32 values per lane (32 threads in a warp): 12 for Julia-1, 32 for GLiDE
const PER_LANE: usize = D / 32;
/// PER_LANE / 4 chunks of 4 (i.e. 32 * 4 = 128 f16 values = 256 bytes per fetch -- yay cache!)
const CHUNK_SIZE: usize = 4;

/// Rows of GLiDE's readout (its 255 options and a row of zeros: `weights::READOUT_ROWS` on the host).
const READOUT_ROWS: usize = 256;
/// Threads per block of `readout` (one block per row): 8 warps of 32 rows each.
const READOUT_BLOCK: usize = 256;

// GEMM constants
/// rows of c per block
const BR: usize = 64;
/// cols of c per block
const BC: usize = 64;
/// k values per slice
const BK: usize = 32;

#[cuda_module]
mod kernels {
    use cuda_device::{
        DynamicSharedArray, SharedArray, device,
        vector::{U16x8, U32x4},
    };

    use crate::helpers::warp_sum;

    use super::*;

    /// tokens -- the request's tokens
    /// table -- the embedding table (\[vocab, D] size)
    ///   should be passed at the span's 128-byte aligned start.
    /// gamma -- emb_norm (\[D] size)
    /// x -- output array, (\[tokens.len(), D] size)
    #[kernel]
    pub fn embed(tokens: &[u32], table: &[f16], gamma: &[f32], eps: f32, x: *mut f16) {
        let tid = thread::index_1d();
        let tid_usz = tid.get();
        let warp_idx = tid_usz / 32;
        let lane_idx = tid_usz % 32;

        if warp_idx >= tokens.len() {
            return;
        }

        let src = &table[tokens[warp_idx] as usize * D..][..D];

        // SAFETY: whole warps (the host launches blocks of a multiple of 32 threads, and the
        // early return is the same for every lane of a warp); src is a row of the table, which
        // starts on a 128-byte boundary (weights::ALIGN_BYTES), as gamma does; warp_idx <
        // tokens.len() and x has tokens.len() * D elements, in a cudarc allocation (at least
        // 256-byte aligned).
        unsafe { embed_row(src.as_ptr(), gamma.as_ptr(), eps, x, warp_idx, lane_idx) }
    }

    /// Row `row` of the residual stream `x` = LayerNorm(`src`)·γ (`src` a row of the embedding
    /// table), by one warp, this thread being its lane `lane_idx`: the body of `embed`, and of the
    /// megakernel's first phase.
    ///
    /// # Safety
    /// All 32 lanes of the warp call it, with the same rows. `src` is D f16 and `x` has more than
    /// `row` rows of D f16, both 8-byte aligned; `gamma` is D f32, 16-byte aligned; no other warp
    /// writes the row.
    #[inline(always)]
    unsafe fn embed_row(
        src: *const f16,
        gamma: *const f32,
        eps: f32,
        x: *mut f16,
        row: usize,
        lane_idx: usize,
    ) {
        let mut v = [0f32; PER_LANE];
        {
            let (chunks, []) = v.as_chunks_mut::<CHUNK_SIZE>() else {
                unreachable!()
            };
            for (j, chunk) in chunks.iter_mut().enumerate() {
                let c = j * 32 + lane_idx;
                // Reading them as U16x4 because this type is aligned to 8 bytes (becomes
                // one 8-byte load), while [f16; 4] is aligned to 2 bytes (becomes four
                // 2-byte loads).
                // SAFETY: c < D / 4, so elements 4c..4c+4 are inside the row. 8-byte aligned: the
                // caller's row is, and chunks are 8 bytes.
                let q = unsafe { *(src.add(c * 4) as *const U16x4) }
                    .to_array()
                    .map(|f| f16::from_bits(f) as f32);
                *chunk = q;
            }
        }
        // SAFETY: all 32 lanes get here (the caller's guarantee).
        let mean = unsafe { warp_sum(v.iter().sum::<f32>()) } / D as f32;
        // SAFETY: as for the mean.
        let var =
            unsafe { warp_sum(v.iter().map(|&a| (a - mean) * (a - mean)).sum::<f32>()) } / D as f32;
        let rstd = 1f32 / (var + eps).sqrt();

        let (chunks, []) = v.as_chunks_mut::<CHUNK_SIZE>() else {
            unreachable!()
        };
        for (j, chunk) in chunks.iter_mut().enumerate() {
            let c = j * 32 + lane_idx;
            // SAFETY: 4c..4c+4 is inside gamma's D values. 16-byte aligned: gamma is, and element
            // 4c is 16c bytes in.
            let gammas = unsafe { *(gamma.add(c * 4) as *const F32x4) }.to_array();
            let out: [_; 4] =
                core::array::from_fn(|i| (((chunk[i] - mean) * rstd * gammas[i]) as f16).to_bits());
            // SAFETY: each lane writes only its own chunks of the warp's row, so no two threads
            // write the same bytes. In bounds and 8-byte aligned: x has the row (D values, 2·D
            // bytes) and is 8-byte aligned, chunks 8 bytes.
            unsafe { *(x.add(row * D + c * 4) as *mut U16x4) = U16x4::new(out) }
        }
    }

    /// The head's input: out = LayerNorm(x)·γ + add per row (the encoder's final norm, then the
    /// question type's embedding), and each output row's Σ and Σ² (of the stored f16 values) into
    /// `stats` (written, not added). One warp per row, as `embed`.
    #[kernel]
    pub fn norm_add(
        x: &[f16],
        gamma: &[f32],
        add: &[f32],
        eps: f32,
        out: *mut f16,
        stats: *mut f32,
    ) {
        let tid = thread::index_1d().get();
        let (row, lane) = (tid / 32, tid % 32);
        if row >= x.len() / D {
            return;
        }
        // SAFETY: whole warps (the host's block size is a multiple of 32) and the early return
        // is the same for a warp's lanes; row < rows of x, out is as long as x and stats has 2
        // values per row; x is a cudarc allocation, gamma and add D-long weight spans
        // (16-byte aligned).
        unsafe {
            norm_add_row(
                x.as_ptr(),
                gamma.as_ptr(),
                add.as_ptr(),
                eps,
                out,
                stats,
                row,
                lane,
            )
        }
    }

    /// Row `row` of `norm_add` (`x` → `out`, its Σ and Σ² into `stats`), by one warp, this thread
    /// being its lane `lane`: the body of `norm_add`, and of the megakernel's head input phase.
    ///
    /// # Safety
    /// All 32 lanes of the warp call it, with the same row. `x` and `out` have more than `row`
    /// rows of D f16 (8-byte aligned), `stats` 2 values per row; `gamma` and `add` are D f32,
    /// 16-byte aligned; no other warp writes the row.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn norm_add_row(
        x: *const f16,
        gamma: *const f32,
        add: *const f32,
        eps: f32,
        out: *mut f16,
        stats: *mut f32,
        row: usize,
        lane: usize,
    ) {
        // SAFETY: the caller's row.
        let src = unsafe { x.add(row * D) };
        let mut v = [0f32; PER_LANE];
        for j in 0..PER_LANE / CHUNK_SIZE {
            let c = j * 32 + lane;
            // SAFETY: c < D / 4, so elements 4c..4c + 4 are inside the row; 8-byte aligned: rows
            // are 2·D bytes.
            let q = unsafe { *(src.add(c * 4) as *const U16x4) }.to_array();
            for i in 0..4 {
                v[j * 4 + i] = f16::from_bits(q[i]) as f32;
            }
        }
        // SAFETY: all 32 lanes get here (the caller's guarantee).
        let mean = unsafe { warp_sum(v.iter().sum::<f32>()) } / D as f32;
        // SAFETY: as for the mean.
        let var =
            unsafe { warp_sum(v.iter().map(|&a| (a - mean) * (a - mean)).sum::<f32>()) } / D as f32;
        let rstd = 1f32 / (var + eps).sqrt();
        let (mut s, mut s2) = (0f32, 0f32);
        for j in 0..PER_LANE / CHUNK_SIZE {
            let c = j * 32 + lane;
            // SAFETY: 4c..4c + 4 is inside gamma's and add's D values; 16-byte aligned (element
            // 4c is 16c bytes in).
            let (g, a) = unsafe {
                (
                    (*(gamma.add(c * 4) as *const F32x4)).to_array(),
                    (*(add.add(c * 4) as *const F32x4)).to_array(),
                )
            };
            let mut o = [0u16; 4];
            for i in 0..4 {
                let y = ((v[j * 4 + i] - mean) * rstd * g[i] + a[i]) as f16;
                o[i] = y.to_bits();
                let y = y as f32;
                s += y;
                s2 += y * y;
            }
            // SAFETY: the caller's row of out; each lane writes its own chunks; 8-byte aligned.
            unsafe { *(out.add(row * D + c * 4) as *mut U16x4) = U16x4::new(o) };
        }
        // SAFETY: as for the mean.
        let (s, s2) = unsafe { (warp_sum(s), warp_sum(s2)) };
        if lane == 0 {
            // SAFETY: stats has 2 values per row.
            unsafe {
                *stats.add(2 * row) = s;
                *stats.add(2 * row + 1) = s2;
            }
        }
    }

    /// The scorer's last linear (D → 1) on the marker rows: logits[i] = y[markers[i]] · w + b.
    /// One warp per marker.
    #[kernel]
    pub fn score(y: &[f16], w: &[f16], b: f32, markers: &[u32], logits: *mut f32) {
        let tid = thread::index_1d().get();
        let (i, lane) = (tid / 32, tid % 32);
        if i >= markers.len() {
            return;
        }
        let row = &y[markers[i] as usize * D..][..D];
        // SAFETY: whole warps, and the early return is the same for a warp's lanes; row is D
        // values of y, w has D; logits has one value per marker.
        unsafe { score_row(row.as_ptr(), w[..D].as_ptr(), b, logits.add(i), lane) };
    }

    /// `*logit = row · w + b` (`row` and `w` D f16) by one warp, this thread being its lane: the
    /// body of `score`, and of the megakernel's last phase.
    ///
    /// # Safety
    /// All 32 lanes of the warp call it, with the same arguments; `logit` is a valid f32 no other
    /// warp writes.
    #[inline(always)]
    unsafe fn score_row(row: *const f16, w: *const f16, b: f32, logit: *mut f32, lane: usize) {
        let mut acc = 0f32;
        for j in 0..PER_LANE {
            let c = j * 32 + lane;
            // SAFETY: c < D.
            acc += unsafe { (*row.add(c) as f32) * (*w.add(c) as f32) };
        }
        // SAFETY: the whole warp is here (the caller's guarantee).
        let acc = unsafe { warp_sum(acc) };
        if lane == 0 {
            // SAFETY: the caller's logit.
            unsafe { *logit = acc + b };
        }
    }

    /// GLiDE's readout: `logits[i·READOUT_ROWS + o]` = LayerNorm(row `rows[i]` of `x`) · row `o`
    /// of `w`, for every `o < READOUT_ROWS` (`w` is `[READOUT_ROWS, D]`, the final norm's γ folded
    /// in, its last row zeros). A block of `READOUT_BLOCK` threads per row: each of its warps
    /// normalizes the row into registers (the same arithmetic as `norm_add_row`), then takes every
    /// `READOUT_BLOCK / 32`-th row of `w`.
    #[kernel]
    pub fn readout(x: &[f16], rows: &[u32], w: &[f16], eps: f32, logits: *mut f32) {
        let tid = thread::index_1d().get();
        let (i, warp, lane) = (tid / READOUT_BLOCK, tid % READOUT_BLOCK / 32, tid % 32);
        if i >= rows.len() {
            return;
        }
        let src = x[rows[i] as usize * D..][..D].as_ptr();
        let w = w[..READOUT_ROWS * D].as_ptr();
        let mut v = [0f32; PER_LANE];
        for j in 0..PER_LANE / CHUNK_SIZE {
            let c = j * 32 + lane;
            // SAFETY: c < D / 4, so elements 4c..4c + 4 are inside the row; 8-byte aligned: x is
            // a cudarc allocation and rows are 2·D bytes.
            let q = unsafe { *(src.add(c * 4) as *const U16x4) }.to_array();
            for k in 0..4 {
                v[j * 4 + k] = f16::from_bits(q[k]) as f32;
            }
        }
        // SAFETY: whole warps: the host launches blocks of READOUT_BLOCK threads, and the early
        // return is the same for a block's threads.
        let mean = unsafe { warp_sum(v.iter().sum::<f32>()) } / D as f32;
        // SAFETY: as for the mean.
        let var =
            unsafe { warp_sum(v.iter().map(|&a| (a - mean) * (a - mean)).sum::<f32>()) } / D as f32;
        let rstd = 1f32 / (var + eps).sqrt();
        for a in v.iter_mut() {
            *a = (*a - mean) * rstd;
        }
        let mut o = warp;
        while o < READOUT_ROWS {
            let mut acc = 0f32;
            for j in 0..PER_LANE / CHUNK_SIZE {
                let c = j * 32 + lane;
                // SAFETY: o < READOUT_ROWS and c < D / 4: inside w; 8-byte aligned (a weight span
                // starts on 128 bytes, rows are 2·D bytes).
                let q = unsafe { *(w.add(o * D + c * 4) as *const U16x4) }.to_array();
                for k in 0..4 {
                    acc += v[j * 4 + k] * f16::from_bits(q[k]) as f32;
                }
            }
            // SAFETY: as for the mean.
            let acc = unsafe { warp_sum(acc) };
            if lane == 0 {
                // SAFETY: the host sizes logits at READOUT_ROWS per row; one writer per value.
                unsafe { *logits.add(i * READOUT_ROWS + o) = acc };
            }
            o += READOUT_BLOCK / 32;
        }
    }

    /// Row i of `a_out` = row `rows[i]` of `a` (`a_w` f16 per row, a multiple of 8), and likewise
    /// for `b` (`b_w`; 0: none): the head's marker rows of qkv and of the stream. One warp per
    /// row, 16-byte chunks.
    #[kernel]
    pub fn gather_rows(
        rows: &[u32],
        a: *const u16,
        a_w: u32,
        a_out: *mut u16,
        b: *const u16,
        b_w: u32,
        b_out: *mut u16,
    ) {
        let tid = thread::index_1d().get();
        let (i, lane) = (tid / 32, tid % 32);
        if i >= rows.len() {
            return;
        }
        let r = rows[i] as usize;
        for (src, w, dst) in [(a, a_w as usize, a_out), (b, b_w as usize, b_out)] {
            // SAFETY: r is a row of src and i one of dst (the host's sizes); w a multiple of 8;
            // cudarc allocations (16-byte aligned); each row of dst has one warp.
            unsafe { gather_row(src, w, dst, r, i, lane) };
        }
    }

    /// Row `i` of `dst` = row `r` of `src` (`w` f16 per row, a multiple of 8), by the 32 lanes of
    /// a warp (this thread lane `lane`), 16-byte chunks.
    ///
    /// # Safety
    /// `r` is a row of `src` and `i` one of `dst`, both 16-byte aligned; no other thread writes
    /// row `i` of `dst`.
    #[inline(always)]
    unsafe fn gather_row(
        src: *const u16,
        w: usize,
        dst: *mut u16,
        r: usize,
        i: usize,
        lane: usize,
    ) {
        let mut c = lane * 8;
        while c < w {
            // SAFETY: c + 8 <= w; 16-byte aligned (rows of a multiple of 8 f16, c a multiple of
            // 8). Each chunk of dst has one writer.
            unsafe { *(dst.add(i * w + c) as *mut U32x4) = *(src.add(r * w + c) as *const U32x4) };
            c += 32 * 8;
        }
    }

    #[kernel]
    pub fn gemm_tiled(a: &[f16], w: &[f16], k: u32, c: *mut f16) {
        let k = k as usize;
        let (m, n) = (a.len() / k, w.len() / k);

        let (r0, c0) = (
            thread::blockIdx_y() as usize * BR,
            thread::blockIdx_x() as usize * BC,
        );
        let tid = thread::threadIdx_x() as usize;
        let (tx, ty) = (tid % 16, tid / 16);
        let (lr, lc) = (tid / 4, (tid % 4) * 8);

        static mut AS: SharedArray<f32, { BK * (BR + 1) }> = SharedArray::UNINIT;
        static mut WS: SharedArray<f32, { BK * (BC + 1) }> = SharedArray::UNINIT;

        let mut acc = [[0f32; 4]; 4];
        let mut k0 = 0;
        while k0 < k {
            let av = if r0 + lr < m {
                // SAFETY: in bounds: row r0 + lr < m, and k0 + lc + 8 <= k because k is a multiple
                //   of BK (the host checks). 16-byte aligned: the element offset
                //   (r0 + lr)·k + k0 + lc is a multiple of 8 (k, k0 and lc all are), and a starts
                //   on a 256-byte boundary (a cudarc allocation).
                unsafe { *(a.as_ptr().add((r0 + lr) * k + k0 + lc) as *const U16x8) }.to_array()
            } else {
                [0; _]
            };
            let wv =
                // SAFETY: in bounds without a check: n is a multiple of BC (the host checks), so
                //   row c0 + lr < n; k0 + lc + 8 <= k as for A. 16-byte aligned: the offset is a
                //   multiple of 8 elements as for A, and w is a weight span, which starts on a
                //   128-byte boundary (weights::ALIGN_BYTES).
                unsafe { *(w.as_ptr().add((c0 + lr) * k + k0 + lc) as *const U16x8) }.to_array();
            #[unroll]
            for i in 0..8 {
                // SAFETY: in bounds: lc + i < BK and lr < BR. No data race: each thread has its
                //   own (lr, lc), so no two threads write the same element, and barrier (2) of the
                //   previous slice ensures no thread is still reading the tile.
                unsafe { AS[(lc + i) * (BR + 1) + lr] = f16::from_bits(av[i]) as f32 };
                // SAFETY: as for AS (BC = BR, so WS has the same padded row length).
                unsafe { WS[(lc + i) * (BR + 1) + lr] = f16::from_bits(wv[i]) as f32 };
            }

            thread::sync_threads();

            #[unroll]
            for kk in 0..BK {
                // SAFETY: in bounds: kk < BK and ty + 16·i < BR. No data race: barrier (1) above
                //   ensures the whole tile is written, and no thread writes it again until every
                //   thread has passed barrier (2).
                let av: [f32; 4] =
                    core::array::from_fn(|i| unsafe { AS[kk * (BR + 1) + ty + 16 * i] });
                // SAFETY: as for av, with tx + 16·j < BC.
                let wv: [f32; 4] =
                    core::array::from_fn(|i| unsafe { WS[kk * (BC + 1) + tx + 16 * i] });
                #[unroll]
                for i in 0..4 {
                    #[unroll]
                    for j in 0..4 {
                        acc[i][j] += av[i] * wv[j];
                    }
                }
            }

            thread::sync_threads();
            k0 += BK;
        }
        #[unroll]
        for i in 0..4 {
            let r = r0 + ty + 16 * i;
            if r < m {
                #[unroll]
                for j in 0..4 {
                    // SAFETY: in bounds: r < m, and the column c0 + tx + 16·j < c0 + BC <= n, and
                    //   c has m·n elements (the host checks). No two threads write the same element:
                    //   each (r, column) has one owner (tx, ty). A single f16 write needs only 2-byte
                    //   alignment, which c has.
                    unsafe { *c.add(r * n + c0 + tx + 16 * j) = acc[i][j] as f16 };
                }
            }
        }
    }

    // -----------------------------------------------------------------------------------------
    // Attention (see attn.rs): o = softmax(q·kᵀ / √64) · v per head, keys limited to
    // |i − j| <= window when window > 0 (the sliding-window layers). Grid (⌈n/64⌉, 6 heads),
    // 128 threads.

    /// Attention for queries q0..q0 + 64 of head `head`, through the shared tiles qs, ks, vs
    /// (each [64][64] f16): the body of `attention`, and a task of the layer kernel. Every thread
    /// of the block runs it.
    ///
    /// With `chunks` > 1, the key blocks are split into `chunks` contiguous ranges and this task
    /// does range `chunk` only, as split-K does for the GEMMs: each range's task writes its
    /// unnormalized output, running max and sum to `ws` (attn::PART floats per thread), and the
    /// last of the (q0, head) tile to arrive (counted in `counters`, which it resets) merges them
    /// in range order and stores o. `ws`, `counters` and `last` (one shared u32) are unused with
    /// one chunk.
    ///
    /// The queries are rows q0.. of `q` (its q third, rows of 3·D like qkv), `nq` rows, and o has
    /// `nq` rows; the keys and values are every row of qkv. Callers pass (qkv, n) except
    /// `attention_rows`, whose query rows aren't positions: it has no window.
    ///
    /// With `SEG` (batches of requests concatenated into one stream), query row i sees only the
    /// keys bounds[2i] ≤ j < bounds[2i + 1] (its own request's rows; `bounds` has a pair per
    /// query row, the rows of a request contiguous and in order), and the window, if any, on top.
    /// A tile may span requests: its key blocks are those of the first query's request start to
    /// the last query's request end. Without `SEG`, or with a null `bounds` (the layer kernel and
    /// the megakernel on one request), every key below n.
    #[device]
    #[allow(clippy::too_many_arguments)]
    fn attention_task<const SEG: bool>(
        bounds: *const u32,
        qkv: *const u16,
        q: *const u16,
        nq: u32,
        o: *mut u16,
        n: u32,
        window: u32,
        q0: u32,
        head: u32,
        chunk: u32,
        chunks: u32,
        ws: *mut f32,
        counters: *mut u32,
        last: *mut u32,
        qs: *mut u16,
        ks: *mut u16,
        vs: *mut u16,
    ) {
        let tid = thread::threadIdx_x();
        let (lane, warp) = (tid & 31, tid >> 5);

        // Key blocks: all, or those the window of any of this block's queries reaches; then this
        // chunk's share of them (possibly none).
        let nb = n.div_ceil(attn::BQ as u32);
        let seg = SEG && !bounds.is_null();
        // seg: the keys of the tile's requests (q0 < nq: callers launch tiles of real rows).
        let (klo, khi) = if seg {
            let qlast = (q0 + attn::BQ as u32 - 1).min(nq - 1);
            // SAFETY: bounds has a pair per query row, and q0, qlast < nq.
            unsafe {
                (
                    *bounds.add(2 * q0 as usize),
                    *bounds.add(2 * qlast as usize + 1),
                )
            }
        } else {
            (0, n)
        };
        let (kb0, kb1) = if seg {
            if window == 0 {
                (klo / attn::BQ as u32, khi.div_ceil(attn::BQ as u32))
            } else {
                let lo = q0.saturating_sub(window).max(klo) / attn::BQ as u32;
                let hi = ((q0 + attn::BQ as u32 - 1 + window).min(khi - 1)) / attn::BQ as u32 + 1;
                (lo, hi)
            }
        } else if window == 0 {
            (0, nb)
        } else {
            let lo = q0.saturating_sub(window) / attn::BQ as u32;
            let hi = ((q0 + attn::BQ as u32 - 1 + window).min(n - 1)) / attn::BQ as u32 + 1;
            (lo, hi)
        };
        let nkb = kb1 - kb0;
        let (kb0, kb1) = (kb0 + chunk * nkb / chunks, kb0 + (chunk + 1) * nkb / chunks);

        // This warp's 16 queries as A fragments, one per 16 dimensions. The first key block's K
        // and V come into registers with Q (one round trip for the three), and each later one
        // while the block computes on the one before (in registers, so the shared tiles stay
        // three).
        let mut qf = [[0u32; 4]; 4];
        let (mut kn, mut vn) = ([U32x4([0; 4]); 4], [U32x4([0; 4]); 4]);
        if kb0 < kb1 {
            let q = attn::load_tile_regs(q, nq, q0, head, 0);
            kn = attn::load_tile_regs(qkv, n, kb0 * attn::BQ as u32, head, 1);
            vn = attn::load_tile_regs(qkv, n, kb0 * attn::BQ as u32, head, 2);
            attn::store_tile(qs, &q);
            thread::sync_threads();
            #[unroll]
            for ks_ in 0..4u32 {
                qf[ks_ as usize] = gemm::ldsm_x4(attn::at(
                    qs,
                    attn::swz64(warp * 16 + (lane & 15), ks_ * 2 + (lane >> 4)),
                ));
            }
        }
        // 1/√64 and log2(e), so the softmax is a bare exp2.
        let scale = core::f32::consts::LOG2_E / 8.0;
        let (g, t) = (lane >> 2, lane & 3);
        let qrow = [q0 + warp * 16 + g, q0 + warp * 16 + g + 8];
        // seg: each of this thread's two rows' own key range (none for rows past nq).
        let mut kr = [[0u32; 2]; 2];
        if seg {
            #[unroll]
            for h in 0..2usize {
                if qrow[h] < nq {
                    // SAFETY: bounds has a pair per query row.
                    kr[h] = unsafe {
                        [
                            *bounds.add(2 * qrow[h] as usize),
                            *bounds.add(2 * qrow[h] as usize + 1),
                        ]
                    };
                }
            }
        }
        let mut mx = [f32::NEG_INFINITY; 2];
        let mut sum = [0f32; 2];
        let mut acc = [[0f32; 4]; 8];

        let mut kb = kb0;
        while kb < kb1 {
            let k0 = kb * attn::BQ as u32;
            attn::store_tile(ks, &kn);
            attn::store_tile(vs, &vn);
            thread::sync_threads();
            // The next key block's, in flight during this one's arithmetic (the barrier at the end
            // of the step keeps ks and vs from being overwritten while read).
            if kb + 1 < kb1 {
                kn = attn::load_tile_regs(qkv, n, k0 + attn::BQ as u32, head, 1);
                vn = attn::load_tile_regs(qkv, n, k0 + attn::BQ as u32, head, 2);
            }

            // S = Q·Kᵀ for this warp's 16 queries × 64 keys: 8 n8 tiles.
            let mut s = [[0f32; 4]; 8];
            let nrow = (lane & 7) + ((lane >> 4) << 3);
            #[unroll]
            for ks_ in 0..4u32 {
                let kc = ks_ * 2 + ((lane >> 3) & 1);
                #[unroll]
                for jp in 0..4u32 {
                    let b = gemm::ldsm_x4(attn::at(ks, attn::swz64(16 * jp + nrow, kc)));
                    gemm::mma(&mut s[2 * jp as usize], &qf[ks_ as usize], b[0], b[1]);
                    gemm::mma(&mut s[2 * jp as usize + 1], &qf[ks_ as usize], b[2], b[3]);
                }
            }

            // Scale, mask (keys past n, outside the window), and the online softmax: each row's
            // values sit in the 4 lanes of a quad (same g), elements 2h, 2h + 1 of every tile.
            #[unroll]
            for h in 0..2usize {
                let mut m = f32::NEG_INFINITY;
                #[unroll]
                for jt in 0..8u32 {
                    #[unroll]
                    for e in 0..2usize {
                        let key = k0 + 8 * jt + 2 * t + e as u32;
                        let q = qrow[h];
                        let near =
                            window == 0 || (if q > key { q - key } else { key - q }) <= window;
                        let v = &mut s[jt as usize][2 * h + e];
                        let mine = if seg {
                            key >= kr[h][0] && key < kr[h][1]
                        } else {
                            key < n
                        };
                        *v = if mine && near {
                            *v * scale
                        } else {
                            f32::NEG_INFINITY
                        };
                        m = if *v > m { *v } else { m };
                    }
                }
                // SAFETY: the whole warp runs this (no divergence in this kernel).
                unsafe {
                    let o1 = gemm::shfl_xor(m, 1);
                    m = if o1 > m { o1 } else { m };
                    let o2 = gemm::shfl_xor(m, 2);
                    m = if o2 > m { o2 } else { m };
                }
                let m_new = if m > mx[h] { m } else { mx[h] };
                // A row with no valid key yet keeps -inf; exp2(-inf - 0) = 0 then.
                let base = if m_new == f32::NEG_INFINITY {
                    0.0
                } else {
                    m_new
                };
                let alpha = attn_exp2(mx[h] - base);
                mx[h] = m_new;
                let mut rs = 0f32;
                #[unroll]
                for jt in 0..8usize {
                    #[unroll]
                    for e in 0..2usize {
                        let p = attn_exp2(s[jt][2 * h + e] - base);
                        s[jt][2 * h + e] = p;
                        rs += p;
                    }
                    acc[jt][2 * h] *= alpha;
                    acc[jt][2 * h + 1] *= alpha;
                }
                // Per-lane partial sums: alpha is the same across the quad, so they reduce at the end.
                sum[h] = sum[h] * alpha + rs;
            }

            // O += P·V: P's accumulators for keys 16kk..16kk + 15 are the A fragment; V via
            // ldmatrix.trans, two dimension tiles per load.
            #[unroll]
            for kk in 0..4usize {
                let a = [
                    gemm::pack(s[2 * kk][0], s[2 * kk][1]),
                    gemm::pack(s[2 * kk][2], s[2 * kk][3]),
                    gemm::pack(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                    gemm::pack(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                ];
                #[unroll]
                for dp in 0..4u32 {
                    let v = attn::ldsm_x4_trans(attn::at(
                        vs,
                        attn::swz64(16 * kk as u32 + (lane & 15), 2 * dp + (lane >> 4)),
                    ));
                    gemm::mma(&mut acc[2 * dp as usize], &a, v[0], v[1]);
                    gemm::mma(&mut acc[2 * dp as usize + 1], &a, v[2], v[3]);
                }
            }
            thread::sync_threads();
            kb += 1;
        }

        if chunks > 1 {
            // SAFETY: the caller sizes ws (attn::PART floats per thread per (tile, chunk)) and
            // zeroes counters (one per (q0, head) tile); last is shared; the whole block is here.
            let merged = unsafe {
                attn::split_merge(
                    &mut acc,
                    &mut sum,
                    &mut mx,
                    ws,
                    counters,
                    (q0 / attn::BQ as u32) * attn::HEADS as u32 + head,
                    chunk,
                    chunks,
                    last,
                )
            };
            if !merged {
                return;
            }
        }

        #[unroll]
        for h in 0..2usize {
            let mut l = sum[h];
            // SAFETY: the whole warp is here.
            unsafe {
                l += gemm::shfl_xor(l, 1);
                l += gemm::shfl_xor(l, 2);
            }
            let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
            if qrow[h] < nq {
                #[unroll]
                for jt in 0..8u32 {
                    let col = head * attn::HD as u32 + 8 * jt + 2 * t;
                    let out = gemm::pack(
                        acc[jt as usize][2 * h] * inv,
                        acc[jt as usize][2 * h + 1] * inv,
                    );
                    // SAFETY: qrow < nq and col + 1 < D: inside o ([nq, D]); 4-byte aligned (even
                    // col); each (row, column pair) has one owner.
                    unsafe {
                        *(o.add(qrow[h] as usize * attn::D + col as usize) as *mut u32) = out
                    };
                }
            }
        }
    }

    #[kernel]
    pub fn attention(qkv: *const u16, o: *mut u16, n: u32, window: u32) {
        static mut QS: SharedArray<u16, { attn::BQ * attn::HD }, 128> = SharedArray::UNINIT;
        static mut KS: SharedArray<u16, { attn::BQ * attn::HD }, 128> = SharedArray::UNINIT;
        static mut VS: SharedArray<u16, { attn::BQ * attn::HD }, 128> = SharedArray::UNINIT;
        let (qs, ks, vs) = (
            core::ptr::addr_of_mut!(QS) as *mut u16,
            core::ptr::addr_of_mut!(KS) as *mut u16,
            core::ptr::addr_of_mut!(VS) as *mut u16,
        );
        attention_task::<false>(
            core::ptr::null(),
            qkv,
            qkv,
            n,
            o,
            n,
            window,
            thread::blockIdx_x() * attn::BQ as u32,
            thread::blockIdx_y(),
            0,
            1,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            qs,
            ks,
            vs,
        );
    }

    /// Global attention for the queries of `q` (`[nq, 3·D]`, its q third) over the keys and
    /// values of every row of `qkv` (`[n, 3·D]`), into `o` (`[nq, D]`): the head's last layer on
    /// its marker rows (`q` holds their gathered qkv rows). Grid (⌈nq/64⌉, 6 heads), 128 threads.
    #[kernel]
    pub fn attention_rows(q: *const u16, nq: u32, qkv: *const u16, o: *mut u16, n: u32) {
        static mut QS: SharedArray<u16, { attn::BQ * attn::HD }, 128> = SharedArray::UNINIT;
        static mut KS: SharedArray<u16, { attn::BQ * attn::HD }, 128> = SharedArray::UNINIT;
        static mut VS: SharedArray<u16, { attn::BQ * attn::HD }, 128> = SharedArray::UNINIT;
        let (qs, ks, vs) = (
            core::ptr::addr_of_mut!(QS) as *mut u16,
            core::ptr::addr_of_mut!(KS) as *mut u16,
            core::ptr::addr_of_mut!(VS) as *mut u16,
        );
        attention_task::<false>(
            core::ptr::null(),
            qkv,
            q,
            nq,
            o,
            n,
            0,
            thread::blockIdx_x() * attn::BQ as u32,
            thread::blockIdx_y(),
            0,
            1,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            qs,
            ks,
            vs,
        );
    }

    /// `attention` on a batch of requests concatenated into one stream of n rows: row i's keys
    /// are bounds[2i] ≤ j < bounds[2i + 1] (its request's rows), within the window too if any.
    #[kernel]
    pub fn attention_seg(qkv: *const u16, o: *mut u16, n: u32, window: u32, bounds: *const u32) {
        static mut QS: SharedArray<u16, { attn::BQ * attn::HD }, 128> = SharedArray::UNINIT;
        static mut KS: SharedArray<u16, { attn::BQ * attn::HD }, 128> = SharedArray::UNINIT;
        static mut VS: SharedArray<u16, { attn::BQ * attn::HD }, 128> = SharedArray::UNINIT;
        let (qs, ks, vs) = (
            core::ptr::addr_of_mut!(QS) as *mut u16,
            core::ptr::addr_of_mut!(KS) as *mut u16,
            core::ptr::addr_of_mut!(VS) as *mut u16,
        );
        attention_task::<true>(
            bounds,
            qkv,
            qkv,
            n,
            o,
            n,
            window,
            thread::blockIdx_x() * attn::BQ as u32,
            thread::blockIdx_y(),
            0,
            1,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            qs,
            ks,
            vs,
        );
    }

    /// `attention_rows` on a batch: query i (a marker row of some request) sees the keys
    /// bounds[2i] ≤ j < bounds[2i + 1] of `qkv` (its request's rows).
    #[kernel]
    pub fn attention_rows_seg(
        q: *const u16,
        nq: u32,
        qkv: *const u16,
        o: *mut u16,
        n: u32,
        bounds: *const u32,
    ) {
        static mut QS: SharedArray<u16, { attn::BQ * attn::HD }, 128> = SharedArray::UNINIT;
        static mut KS: SharedArray<u16, { attn::BQ * attn::HD }, 128> = SharedArray::UNINIT;
        static mut VS: SharedArray<u16, { attn::BQ * attn::HD }, 128> = SharedArray::UNINIT;
        let (qs, ks, vs) = (
            core::ptr::addr_of_mut!(QS) as *mut u16,
            core::ptr::addr_of_mut!(KS) as *mut u16,
            core::ptr::addr_of_mut!(VS) as *mut u16,
        );
        attention_task::<true>(
            bounds,
            qkv,
            q,
            nq,
            o,
            n,
            0,
            thread::blockIdx_x() * attn::BQ as u32,
            thread::blockIdx_y(),
            0,
            1,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            qs,
            ks,
            vs,
        );
    }

    #[inline(always)]
    fn attn_exp2(x: f32) -> f32 {
        let r: f32;
        // SAFETY: register-only.
        unsafe { cuda_device::ptx_asm!("ex2.approx.ftz.f32 %0, %1;", out("=f") r, in("f") x) };
        r
    }

    // -----------------------------------------------------------------------------------------
    // One encoder layer as one persistent launch: the five steps of a layer as
    // phases, each a list of tasks that every block strides over, with a grid barrier between
    // phases. The tasks are the per-step kernels' own (gemm_tile, attention_task), so the
    // arithmetic is theirs. Grid: at most as many blocks as fit on the GPU at once (a
    // cooperative launch), 128 threads.
    //
    // Phases: qkv (+ RoPE; LayerNorm folded in when qkv_colsum isn't null), attention, wo
    // (+ residual, statistics into stats_attn), wi (LayerNorm, GeGLU), wo_mlp (+ residual,
    // statistics into stats_mlp). stats_attn is cleared before the first phase (its last reader
    // was the previous layer's wi), stats_mlp during wo (its reader, qkv, is done).
    //
    // Each GEMM phase has its own tile and split-K, `mis` and `splits` holding 4 bits per
    // GEMM (qkv, wo, wi, wo_mlp from the low end): a tile code (`ptile`: 1, 2 for 32- and
    // 64-row tiles 64 wide; in GLiDE's builds also 4, 128 × 64, and 8, 128 × 128), 1-4
    // splits. Attention splits each (64 queries, head) tile's key blocks into `kv_chunks` tasks.
    // The split-K and key-range partials share `ws` and `counters` (their phases don't overlap).
    //
    // `phases` bits 0-4 select which phases run, with a grid barrier between two consecutive
    // selected phases only: 0x1f is the whole layer; one bit runs one phase, as a plain launch
    // per phase would (for measuring what the barriers cost against launch boundaries). Bit 8:
    // the original two-fence barrier (gemm::grid_sync) instead of grid_sync_lean. `bar` counts
    // barrier arrivals over the kernel's lifetime: the b-th barrier of this launch waits for
    // bar_base + b·gridDim.x arrivals, and the host adds (barriers per launch)·gridDim.x per
    // launch.
    //
    // `prof`, when not null, gets timestamps (see `prof`): PROF_WORDS u64 per block.
    //
    // `bounds`, when not null: a batch of requests concatenated into the m rows, each row's
    // attention limited to its request's keys (see `attention_task`); null: one request.
    #[kernel]
    pub fn layer(
        x: *mut u16,
        qkv: *mut u16,
        o: *mut u16,
        mbuf: *mut u16,
        stats_attn: *mut f32,
        stats_mlp: *mut f32,
        ws: *mut f32,
        counters: *mut u32,
        bar: *mut u32,
        bar_base: u32,
        wqkv: *const u16,
        qkv_colsum: *const f32,
        rope: *const f32,
        wo: *const u16,
        wi: *const u16,
        wi_colsum: *const f32,
        wo_mlp: *const u16,
        m: u32,
        inter: u32,
        eps: f32,
        window: u32,
        mis: u32,
        splits: u32,
        kv_chunks: u32,
        phases: u32,
        prof: *mut u64,
        bounds: *const u32,
    ) {
        // GEMM stages and attention's three tiles share one buffer, phase by phase.
        #[cfg(not(feature = "glide"))]
        static mut SMEM: SharedArray<u16, PSMEM, 128> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        #[cfg(not(feature = "glide"))]
        let smem = core::ptr::addr_of_mut!(SMEM) as *mut u16;
        // GLiDE's builds: PSMEM u16 of dynamic shared memory (the host's persistent_smem_bytes).
        #[cfg(feature = "glide")]
        let smem = dyn_smem();
        let last = core::ptr::addr_of_mut!(LAST) as *mut u32;
        let tile_halves = attn::BQ * attn::HD;
        // SAFETY: three [64][64] tiles in SMEM.
        let (qs, ks, vs) = unsafe { (smem, smem.add(tile_halves), smem.add(2 * tile_halves)) };
        let (blk, nblk, tid) = (
            thread::blockIdx_x(),
            thread::gridDim_x(),
            thread::threadIdx_x(),
        );
        let null = core::ptr::null::<f32>();
        let (d, d3) = (attn::D as u32, 3 * attn::D as u32);
        let mi = |g: u32| (mis >> (4 * g)) & 15;
        let sp = |g: u32| (splits >> (4 * g)) & 15;
        let on = |p: u32| (phases >> p) & 1 != 0;
        let lean = (phases >> 8) & 1 == 0;
        // Barriers passed so far in this launch.
        let mut nbar = 0u32;

        // qkv: x → qkv, LayerNorm (from layer 1) and RoPE.
        if on(0) {
            // SAFETY: prof is null or has PROF_WORDS per block; stamp 0 starts phase 0.
            unsafe { prof::stamp(prof, 0, 0) };
            // Clear stats_attn, which wo accumulates into.
            let mut i = blk * 128 + tid;
            while i < 2 * m {
                // SAFETY: stats_attn has 2m values.
                unsafe { *stats_attn.add(i as usize) = 0.0 };
                i += nblk * 128;
            }
            let mut t = blk;
            while t < ptasks(mi(0), m, d3, sp(0)) {
                // SAFETY: as for phase 0 (prof); this phase's task words.
                let tp = unsafe { prof::task_words(prof, 0) };
                if qkv_colsum.is_null() {
                    ptask::<EPI_ROPE>(
                        mi(0), t, sp(0), x, wqkv, qkv, null as _, ws, counters, stats_mlp,
                        qkv_colsum, null as _, m, d3, d, eps, rope, smem, last, tp,
                    );
                } else {
                    ptask::<{ EPI_LN | EPI_ROPE }>(
                        mi(0), t, sp(0), x, wqkv, qkv, null as _, ws, counters, stats_mlp,
                        qkv_colsum, null as _, m, d3, d, eps, rope, smem, last, tp,
                    );
                }
                t += nblk;
            }
            // SAFETY: as for phase 0 (every thread of the block gets here).
            unsafe { prof::task_flush(prof::task_words(prof, 0)) };
            // SAFETY: as above; every thread of the block gets here.
            unsafe { prof::stamp_end(prof, 0) };
            if on(1) {
                nbar += 1;
                // SAFETY: every thread of every block gets here, once per barrier; the host
                // launches cooperatively whenever two consecutive phases run.
                unsafe { layer_sync(lean, bar, bar_base.wrapping_add(nbar * nblk)) };
            }
        }

        // Attention: qkv → o, a task per (64 queries, head, key range), heads and ranges
        // adjacent.
        if on(1) {
            // SAFETY: as for phase 0.
            unsafe { prof::stamp(prof, 1, 2) };
            let mut t = blk;
            while t < m.div_ceil(attn::BQ as u32) * attn::HEADS as u32 * kv_chunks {
                let tile = t / kv_chunks;
                attention_task::<true>(
                    bounds,
                    qkv,
                    qkv,
                    m,
                    o,
                    m,
                    window,
                    (tile / attn::HEADS as u32) * attn::BQ as u32,
                    tile % attn::HEADS as u32,
                    t % kv_chunks,
                    kv_chunks,
                    ws,
                    counters,
                    last,
                    qs,
                    ks,
                    vs,
                );
                t += nblk;
            }
            // SAFETY: as for phase 0.
            unsafe { prof::stamp_end(prof, 1) };
            if on(2) {
                nbar += 1;
                // SAFETY: as above.
                unsafe { layer_sync(lean, bar, bar_base.wrapping_add(nbar * nblk)) };
            }
        }

        // wo: x += o · Woᵀ, row statistics into stats_attn.
        if on(2) {
            // SAFETY: as for phase 0.
            unsafe { prof::stamp(prof, 2, 4) };
            // Clear stats_mlp, which wo_mlp accumulates into (qkv has read it).
            let mut i = blk * 128 + tid;
            while i < 2 * m {
                // SAFETY: stats_mlp has 2m values.
                unsafe { *stats_mlp.add(i as usize) = 0.0 };
                i += nblk * 128;
            }
            let mut t = blk;
            while t < ptasks(mi(1), m, d, sp(1)) {
                // SAFETY: as for phase 0 (prof); this phase's task words.
                let tp = unsafe { prof::task_words(prof, 1) };
                ptask::<{ EPI_RES | EPI_STATS }>(
                    mi(1), t, sp(1), o, wo, x, x, ws, counters, null, null, stats_attn, m, d, d,
                    eps, null, smem, last, tp,
                );
                t += nblk;
            }
            // SAFETY: as for phase 0 (every thread of the block gets here).
            unsafe { prof::task_flush(prof::task_words(prof, 1)) };
            // SAFETY: as for phase 0.
            unsafe { prof::stamp_end(prof, 2) };
            if on(3) {
                nbar += 1;
                // SAFETY: as above.
                unsafe { layer_sync(lean, bar, bar_base.wrapping_add(nbar * nblk)) };
            }
        }

        // wi: m = GeGLU(LN(x) · Wiᵀ).
        if on(3) {
            // SAFETY: as for phase 0.
            unsafe { prof::stamp(prof, 3, 6) };
            let mut t = blk;
            while t < ptasks(mi(2), m, 2 * inter, sp(2)) {
                // SAFETY: as for phase 0 (prof); this phase's task words.
                let tp = unsafe { prof::task_words(prof, 2) };
                ptask::<{ EPI_LN | EPI_GEGLU }>(
                    mi(2), t, sp(2), x, wi, mbuf, null as _, ws, counters, stats_attn, wi_colsum,
                    null as _, m, 2 * inter, d, eps, null, smem, last, tp,
                );
                t += nblk;
            }
            // SAFETY: as for phase 0 (every thread of the block gets here).
            unsafe { prof::task_flush(prof::task_words(prof, 2)) };
            // SAFETY: as for phase 0.
            unsafe { prof::stamp_end(prof, 3) };
            if on(4) {
                nbar += 1;
                // SAFETY: as above.
                unsafe { layer_sync(lean, bar, bar_base.wrapping_add(nbar * nblk)) };
            }
        }

        // wo_mlp: x += m · Wo_mlpᵀ, row statistics into stats_mlp.
        if on(4) {
            // SAFETY: as for phase 0.
            unsafe { prof::stamp(prof, 4, 8) };
            let mut t = blk;
            while t < ptasks(mi(3), m, d, sp(3)) {
                // SAFETY: as for phase 0 (prof); this phase's task words.
                let tp = unsafe { prof::task_words(prof, 3) };
                ptask::<{ EPI_RES | EPI_STATS }>(
                    mi(3), t, sp(3), mbuf, wo_mlp, x, x, ws, counters, null, null, stats_mlp, m,
                    d, inter, eps, null, smem, last, tp,
                );
                t += nblk;
            }
            // SAFETY: as for phase 0 (every thread of the block gets here).
            unsafe { prof::task_flush(prof::task_words(prof, 3)) };
            // SAFETY: as for phase 0.
            unsafe { prof::stamp_end(prof, 4) };
        }
    }

    /// The layer kernel's grid barrier: `gemm::grid_sync_lean`, or `grid_sync` (for comparison).
    ///
    /// # Safety
    /// As `gemm::grid_sync`.
    #[inline(always)]
    unsafe fn layer_sync(lean: bool, bar: *mut u32, target: u32) {
        // SAFETY: the caller's guarantees are grid_sync's.
        unsafe {
            if lean {
                gemm::grid_sync_lean(bar, target)
            } else {
                gemm::grid_sync(bar, target)
            }
        }
    }

    // -----------------------------------------------------------------------------------------
    // The megakernel: the embedding and every encoder layer as one persistent launch. A first
    // phase embeds the tokens (`embed`'s arithmetic, one warp per token, the grid striding over
    // them); then, per layer, the layer kernel's five phases with the same tasks, plans, scratch
    // and statistics clearing, and a grid barrier (gemm::grid_sync_lean) before each phase:
    // where `layer` has a launch boundary between two layers, a barrier too. One grid for the
    // whole launch.
    //
    // What changes from layer to layer comes from `layers`, LAYER_WORDS u64 per layer (the
    // host's `GpuWeights::layer_table`): the addresses of wqkv, qkv_colsum (0: no LayerNorm,
    // layer 0), the RoPE table, wo, wi, wi_colsum and wo_mlp, then whether the layer is global
    // (else its attention has `window`). Global layers split attention's keys `kv_global` ways,
    // the others `kv_local`. The rest is as in `layer`.
    //
    // The statistics buffers across layers: stats_attn is cleared in each layer's qkv phase;
    // its last reader, the layer before's wi, is two barriers back, and its writer, wo, two
    // ahead. stats_mlp is cleared during wo: its reader, this layer's qkv, is two barriers
    // back, and its writer, wo_mlp, two ahead; the next layer's qkv reads it a barrier after
    // that. Layer 0's qkv reads neither (no LayerNorm), so the embedding writes no statistics.
    //
    // Barriers: one before each layer's qkv (after the embedding, or the layer before) and four
    // inside the layer, 5·n_layers in all, each passed once by every block (blocks with no task
    // in a phase too); the b-th waits for bar_base + b·gridDim.x arrivals, and the host adds
    // 5·n_layers·gridDim.x per launch. With n_layers = 0, the embedding alone, no barrier.
    //
    // With a `head` table (not null), the head follows in the same launch (`head_phases`): one
    // launch from the token ids to the logits, 5·n_head + 4 more barriers. Null: the encoder
    // alone, as before (the head's other arguments unused).
    //
    // `model_pre` / `model_head_pre` (PRE): before each barrier into a GEMM phase, every block issues an L2
    // prefetch of the W rows of its first task in that phase (`prefetch_w`), so the weights'
    // first DRAM reads overlap the barrier's wait. Not a register prefetch into gemm::mainloop:
    // its first loads are A's and W's together, through `gemm_tile`, a call shared by every
    // GEMM kernel; holding W tiles in registers across the barrier would mean a new mainloop
    // entry for every caller. A prefetch changes no value, so the results are the same. A
    // compile-time switch (separate kernels), not a runtime argument, so `model` and
    // `model_head` carry no preload code and keep their registers.
    //
    // `model_batch` / `model_batch_pre` (SEG): a batch of requests concatenated into the m rows,
    // as in `layer` with `bounds`: each row's attention limited to its request's keys (`bounds`),
    // and the RoPE tables `brope_global` / `brope_local` (m positions, starting again at each
    // request) instead of the layer records' word 2. Separate kernels, as for PRE: the per-request
    // key ranges cost `model` 6% on GLiDE-0.4B at 512 tokens (A500, 600 MHz) when it carried them.

    /// u64 words per layer in the megakernel's `layers` (the host's weights::LAYER_WORDS).
    const LAYER_WORDS: usize = 8;

    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub fn model(
        tokens: *const u32,
        table: *const f16,
        gamma: *const f32,
        x: *mut u16,
        qkv: *mut u16,
        o: *mut u16,
        mbuf: *mut u16,
        stats_attn: *mut f32,
        stats_mlp: *mut f32,
        ws: *mut f32,
        counters: *mut u32,
        bar: *mut u32,
        bar_base: u32,
        layers: *const u64,
        n_layers: u32,
        m: u32,
        inter: u32,
        eps: f32,
        window: u32,
        mis: u32,
        splits: u32,
        kv_global: u32,
        kv_local: u32,
    ) {
        // As in `layer`.
        #[cfg(not(feature = "glide"))]
        static mut SMEM: SharedArray<u16, PSMEM, 128> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        #[cfg(not(feature = "glide"))]
        let smem = core::ptr::addr_of_mut!(SMEM) as *mut u16;
        // GLiDE's builds: PSMEM u16 of dynamic shared memory (the host's persistent_smem_bytes).
        #[cfg(feature = "glide")]
        let smem = dyn_smem();
        let last = core::ptr::addr_of_mut!(LAST) as *mut u32;
        // SAFETY: the host's guarantees (see above); no head.
        unsafe {
            model_body::<false, false>(
                tokens, table, gamma, x, qkv, o, mbuf, stats_attn, stats_mlp, ws, counters, bar,
                bar_base, layers, n_layers, m, inter, eps, window, mis, splits, kv_global,
                kv_local, core::ptr::null(), core::ptr::null(), 0, 0, 0, 0, 0, 0, core::ptr::null(),
                core::ptr::null(), core::ptr::null(), smem, last,
            )
        }
    }

    /// `model` with the L2 preload (see above).
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub fn model_pre(
        tokens: *const u32,
        table: *const f16,
        gamma: *const f32,
        x: *mut u16,
        qkv: *mut u16,
        o: *mut u16,
        mbuf: *mut u16,
        stats_attn: *mut f32,
        stats_mlp: *mut f32,
        ws: *mut f32,
        counters: *mut u32,
        bar: *mut u32,
        bar_base: u32,
        layers: *const u64,
        n_layers: u32,
        m: u32,
        inter: u32,
        eps: f32,
        window: u32,
        mis: u32,
        splits: u32,
        kv_global: u32,
        kv_local: u32,
    ) {
        // As in `layer`.
        #[cfg(not(feature = "glide"))]
        static mut SMEM: SharedArray<u16, PSMEM, 128> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        #[cfg(not(feature = "glide"))]
        let smem = core::ptr::addr_of_mut!(SMEM) as *mut u16;
        // GLiDE's builds: PSMEM u16 of dynamic shared memory (the host's persistent_smem_bytes).
        #[cfg(feature = "glide")]
        let smem = dyn_smem();
        let last = core::ptr::addr_of_mut!(LAST) as *mut u32;
        // SAFETY: the host's guarantees (see above); no head.
        unsafe {
            model_body::<true, false>(
                tokens, table, gamma, x, qkv, o, mbuf, stats_attn, stats_mlp, ws, counters, bar,
                bar_base, layers, n_layers, m, inter, eps, window, mis, splits, kv_global,
                kv_local, core::ptr::null(), core::ptr::null(), 0, 0, 0, 0, 0, 0, core::ptr::null(),
                core::ptr::null(), core::ptr::null(), smem, last,
            )
        }
    }

    /// `model` on a batch of concatenated requests (`bounds`, see above): a kernel of its own so
    /// that `model` keeps its attention and registers.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub fn model_batch(
        tokens: *const u32,
        table: *const f16,
        gamma: *const f32,
        x: *mut u16,
        qkv: *mut u16,
        o: *mut u16,
        mbuf: *mut u16,
        stats_attn: *mut f32,
        stats_mlp: *mut f32,
        ws: *mut f32,
        counters: *mut u32,
        bar: *mut u32,
        bar_base: u32,
        layers: *const u64,
        n_layers: u32,
        m: u32,
        inter: u32,
        eps: f32,
        window: u32,
        mis: u32,
        splits: u32,
        kv_global: u32,
        kv_local: u32,
        brope_global: *const f32,
        brope_local: *const f32,
        bounds: *const u32,
    ) {
        // As in `layer`.
        #[cfg(not(feature = "glide"))]
        static mut SMEM: SharedArray<u16, PSMEM, 128> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        #[cfg(not(feature = "glide"))]
        let smem = core::ptr::addr_of_mut!(SMEM) as *mut u16;
        // GLiDE's builds: PSMEM u16 of dynamic shared memory (the host's persistent_smem_bytes).
        #[cfg(feature = "glide")]
        let smem = dyn_smem();
        let last = core::ptr::addr_of_mut!(LAST) as *mut u32;
        // SAFETY: the host's guarantees (see above); no head.
        unsafe {
            model_body::<false, true>(
                tokens, table, gamma, x, qkv, o, mbuf, stats_attn, stats_mlp, ws, counters, bar,
                bar_base, layers, n_layers, m, inter, eps, window, mis, splits, kv_global,
                kv_local, core::ptr::null(), core::ptr::null(), 0, 0, 0, 0, 0, 0, brope_global,
                brope_local, bounds, smem, last,
            )
        }
    }

    /// `model_batch` with the L2 preload.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub fn model_batch_pre(
        tokens: *const u32,
        table: *const f16,
        gamma: *const f32,
        x: *mut u16,
        qkv: *mut u16,
        o: *mut u16,
        mbuf: *mut u16,
        stats_attn: *mut f32,
        stats_mlp: *mut f32,
        ws: *mut f32,
        counters: *mut u32,
        bar: *mut u32,
        bar_base: u32,
        layers: *const u64,
        n_layers: u32,
        m: u32,
        inter: u32,
        eps: f32,
        window: u32,
        mis: u32,
        splits: u32,
        kv_global: u32,
        kv_local: u32,
        brope_global: *const f32,
        brope_local: *const f32,
        bounds: *const u32,
    ) {
        // As in `layer`.
        #[cfg(not(feature = "glide"))]
        static mut SMEM: SharedArray<u16, PSMEM, 128> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        #[cfg(not(feature = "glide"))]
        let smem = core::ptr::addr_of_mut!(SMEM) as *mut u16;
        // GLiDE's builds: PSMEM u16 of dynamic shared memory (the host's persistent_smem_bytes).
        #[cfg(feature = "glide")]
        let smem = dyn_smem();
        let last = core::ptr::addr_of_mut!(LAST) as *mut u32;
        // SAFETY: the host's guarantees (see above); no head.
        unsafe {
            model_body::<true, true>(
                tokens, table, gamma, x, qkv, o, mbuf, stats_attn, stats_mlp, ws, counters, bar,
                bar_base, layers, n_layers, m, inter, eps, window, mis, splits, kv_global,
                kv_local, core::ptr::null(), core::ptr::null(), 0, 0, 0, 0, 0, 0, brope_global,
                brope_local, bounds, smem, last,
            )
        }
    }

    /// `model` with the head after the encoder (`head_phases`): one launch from the token ids
    /// to the logits. A kernel of its own so that `model` keeps its registers.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub fn model_head(
        tokens: *const u32,
        table: *const f16,
        gamma: *const f32,
        x: *mut u16,
        qkv: *mut u16,
        o: *mut u16,
        mbuf: *mut u16,
        stats_attn: *mut f32,
        stats_mlp: *mut f32,
        ws: *mut f32,
        counters: *mut u32,
        bar: *mut u32,
        bar_base: u32,
        layers: *const u64,
        n_layers: u32,
        m: u32,
        inter: u32,
        eps: f32,
        window: u32,
        mis: u32,
        splits: u32,
        kv_global: u32,
        kv_local: u32,
        head: *const u64,
        hbuf: *const u64,
        n_head: u32,
        qtype: u32,
        n_markers: u32,
        ff: u32,
        hmis: u32,
        hsplits: u32,
    ) {
        // As in `layer`.
        #[cfg(not(feature = "glide"))]
        static mut SMEM: SharedArray<u16, PSMEM, 128> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        #[cfg(not(feature = "glide"))]
        let smem = core::ptr::addr_of_mut!(SMEM) as *mut u16;
        // GLiDE's builds: PSMEM u16 of dynamic shared memory (the host's persistent_smem_bytes).
        #[cfg(feature = "glide")]
        let smem = dyn_smem();
        let last = core::ptr::addr_of_mut!(LAST) as *mut u32;
        // SAFETY: the host's guarantees (see above and `head_phases`).
        unsafe {
            model_body::<false, false>(
                tokens, table, gamma, x, qkv, o, mbuf, stats_attn, stats_mlp, ws, counters, bar,
                bar_base, layers, n_layers, m, inter, eps, window, mis, splits, kv_global,
                kv_local, head, hbuf, n_head, qtype, n_markers, ff, hmis, hsplits,
                core::ptr::null(), core::ptr::null(), core::ptr::null(), smem, last,
            )
        }
    }

    /// `model_head` with the L2 preload (see above).
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub fn model_head_pre(
        tokens: *const u32,
        table: *const f16,
        gamma: *const f32,
        x: *mut u16,
        qkv: *mut u16,
        o: *mut u16,
        mbuf: *mut u16,
        stats_attn: *mut f32,
        stats_mlp: *mut f32,
        ws: *mut f32,
        counters: *mut u32,
        bar: *mut u32,
        bar_base: u32,
        layers: *const u64,
        n_layers: u32,
        m: u32,
        inter: u32,
        eps: f32,
        window: u32,
        mis: u32,
        splits: u32,
        kv_global: u32,
        kv_local: u32,
        head: *const u64,
        hbuf: *const u64,
        n_head: u32,
        qtype: u32,
        n_markers: u32,
        ff: u32,
        hmis: u32,
        hsplits: u32,
    ) {
        // As in `layer`.
        #[cfg(not(feature = "glide"))]
        static mut SMEM: SharedArray<u16, PSMEM, 128> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
        #[cfg(not(feature = "glide"))]
        let smem = core::ptr::addr_of_mut!(SMEM) as *mut u16;
        // GLiDE's builds: PSMEM u16 of dynamic shared memory (the host's persistent_smem_bytes).
        #[cfg(feature = "glide")]
        let smem = dyn_smem();
        let last = core::ptr::addr_of_mut!(LAST) as *mut u32;
        // SAFETY: the host's guarantees (see above and `head_phases`).
        unsafe {
            model_body::<true, false>(
                tokens, table, gamma, x, qkv, o, mbuf, stats_attn, stats_mlp, ws, counters, bar,
                bar_base, layers, n_layers, m, inter, eps, window, mis, splits, kv_global,
                kv_local, head, hbuf, n_head, qtype, n_markers, ff, hmis, hsplits,
                core::ptr::null(), core::ptr::null(), core::ptr::null(), smem, last,
            )
        }
    }

    /// The body of `model`, `model_head`, `model_batch` and their `_pre` twins (`head` null: no
    /// head; PRE: the L2 preload; SEG: a batch, `bounds` and the `brope_*` tables, which are
    /// unused otherwise), through the shared buffer
    /// `smem` (three [64][64] f16 tiles) and the shared u32 `last`. Inlined, so `model`'s
    /// constant null head leaves no head code in it.
    ///
    /// # Safety
    /// As the kernels': every thread of every block of a cooperative launch of 128-thread blocks
    /// calls it, with the host's buffers and tables.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn model_body<const PRE: bool, const SEG: bool>(
        tokens: *const u32,
        table: *const f16,
        gamma: *const f32,
        x: *mut u16,
        qkv: *mut u16,
        o: *mut u16,
        mbuf: *mut u16,
        stats_attn: *mut f32,
        stats_mlp: *mut f32,
        ws: *mut f32,
        counters: *mut u32,
        bar: *mut u32,
        bar_base: u32,
        layers: *const u64,
        n_layers: u32,
        m: u32,
        inter: u32,
        eps: f32,
        window: u32,
        mis: u32,
        splits: u32,
        kv_global: u32,
        kv_local: u32,
        head: *const u64,
        hbuf: *const u64,
        n_head: u32,
        qtype: u32,
        n_markers: u32,
        ff: u32,
        hmis: u32,
        hsplits: u32,
        brope_global: *const f32,
        brope_local: *const f32,
        bounds: *const u32,
        smem: *mut u16,
        last: *mut u32,
    ) {
        let tile_halves = attn::BQ * attn::HD;
        // SAFETY: three [64][64] tiles in SMEM.
        let (qs, ks, vs) = unsafe { (smem, smem.add(tile_halves), smem.add(2 * tile_halves)) };
        let (blk, nblk, tid) = (
            thread::blockIdx_x(),
            thread::gridDim_x(),
            thread::threadIdx_x(),
        );
        let null = core::ptr::null::<f32>();
        let (d, d3) = (attn::D as u32, 3 * attn::D as u32);
        let mi = |g: u32| (mis >> (4 * g)) & 15;
        let sp = |g: u32| (splits >> (4 * g)) & 15;
        // The target of the barrier before phase `p` of layer `l`: the (5l + p + 1)-th of this
        // launch.
        let target = |l: u32, p: u32| bar_base.wrapping_add((5 * l + p + 1) * nblk);
        // With PRE: an L2 prefetch of this block's first task's W rows in the next phase
        // (an n-column, k-deep GEMM in tiles of code `code`, `splits` ways), before the barrier.
        let pre = |w: *const u16, n: u32, k: u32, code: u32, splits: u32| {
            if PRE {
                prefetch_w(w, m, n, k, code, splits);
            }
        };

        // The embedding: token row → x, a warp per row.
        let mut row = blk * 4 + tid / 32;
        while row < m {
            // SAFETY: row < m, the number of tokens and of x's rows; the host's token ids are
            // rows of the table, which is 128-byte aligned as gamma is, and x is a cudarc
            // allocation; the block has 4 whole warps, each with its own rows, the same for its
            // 32 lanes.
            unsafe {
                let token = *tokens.add(row as usize) as usize;
                embed_row(
                    table.add(token * D),
                    gamma,
                    eps,
                    x as *mut f16,
                    row as usize,
                    (tid % 32) as usize,
                );
            }
            row += nblk * 4;
        }

        let mut l = 0u32;
        while l < n_layers {
            // SAFETY: LAYER_WORDS words per layer, for n_layers layers.
            let lay = unsafe { layers.add(l as usize * LAYER_WORDS) };

            // qkv: x → qkv, LayerNorm (from layer 1) and RoPE.
            // SAFETY: word 0 of the layer's record.
            pre(unsafe { *lay } as *const u16, d3, d, mi(0), sp(0));
            // SAFETY: every thread of every block gets here, once per barrier; the host launches
            // cooperatively.
            unsafe { gemm::grid_sync_lean(bar, target(l, 0)) };
            {
                // Clear stats_attn, which wo accumulates into.
                let mut i = blk * 128 + tid;
                while i < 2 * m {
                    // SAFETY: stats_attn has 2m values.
                    unsafe { *stats_attn.add(i as usize) = 0.0 };
                    i += nblk * 128;
                }
                // SAFETY: words 0-2 and 7 of the layer's record.
                let (wqkv, qkv_colsum, rope, global) = unsafe {
                    (
                        *lay as *const u16,
                        *lay.add(1) as *const f32,
                        *lay.add(2) as *const f32,
                        *lay.add(7) != 0,
                    )
                };
                // A batch: its own tables, positions starting again at each request.
                let rope = match (!SEG || bounds.is_null(), global) {
                    (true, _) => rope,
                    (false, true) => brope_global,
                    (false, false) => brope_local,
                };
                let mut t = blk;
                while t < ptasks(mi(0), m, d3, sp(0)) {
                    if qkv_colsum.is_null() {
                        ptask::<EPI_ROPE>(
                            mi(0), t, sp(0), x, wqkv, qkv, null as _, ws, counters, stats_mlp,
                            qkv_colsum, null as _, m, d3, d, eps, rope, smem, last,
                            core::ptr::null_mut(),
                        );
                    } else {
                        ptask::<{ EPI_LN | EPI_ROPE }>(
                            mi(0), t, sp(0), x, wqkv, qkv, null as _, ws, counters, stats_mlp,
                            qkv_colsum, null as _, m, d3, d, eps, rope, smem, last,
                            core::ptr::null_mut(),
                        );
                    }
                    t += nblk;
                }
            }

            // Attention: qkv → o, a task per (64 queries, head, key range).
            // SAFETY: as above.
            unsafe { gemm::grid_sync_lean(bar, target(l, 1)) };
            {
                // SAFETY: word 7 of the layer's record.
                let global = unsafe { *lay.add(7) } != 0;
                let (win, kv_chunks) = if global {
                    (0, kv_global)
                } else {
                    (window, kv_local)
                };
                let mut t = blk;
                while t < m.div_ceil(attn::BQ as u32) * attn::HEADS as u32 * kv_chunks {
                    let tile = t / kv_chunks;
                    attention_task::<SEG>(
                        bounds,
                        qkv,
                        qkv,
                        m,
                        o,
                        m,
                        win,
                        (tile / attn::HEADS as u32) * attn::BQ as u32,
                        tile % attn::HEADS as u32,
                        t % kv_chunks,
                        kv_chunks,
                        ws,
                        counters,
                        last,
                        qs,
                        ks,
                        vs,
                    );
                    t += nblk;
                }
            }

            // wo: x += o · Woᵀ, row statistics into stats_attn.
            // SAFETY: word 3 of the layer's record.
            pre(unsafe { *lay.add(3) } as *const u16, d, d, mi(1), sp(1));
            // SAFETY: as above.
            unsafe { gemm::grid_sync_lean(bar, target(l, 2)) };
            {
                // Clear stats_mlp, which wo_mlp accumulates into (qkv has read it).
                let mut i = blk * 128 + tid;
                while i < 2 * m {
                    // SAFETY: stats_mlp has 2m values.
                    unsafe { *stats_mlp.add(i as usize) = 0.0 };
                    i += nblk * 128;
                }
                // SAFETY: word 3 of the layer's record.
                let wo = unsafe { *lay.add(3) } as *const u16;
                let mut t = blk;
                while t < ptasks(mi(1), m, d, sp(1)) {
                    ptask::<{ EPI_RES | EPI_STATS }>(
                        mi(1), t, sp(1), o, wo, x, x, ws, counters, null, null, stats_attn, m, d,
                        d, eps, null, smem, last, core::ptr::null_mut(),
                    );
                    t += nblk;
                }
            }

            // wi: m = GeGLU(LN(x) · Wiᵀ).
            // SAFETY: word 4 of the layer's record.
            pre(unsafe { *lay.add(4) } as *const u16, 2 * inter, d, mi(2), sp(2));
            // SAFETY: as above.
            unsafe { gemm::grid_sync_lean(bar, target(l, 3)) };
            {
                // SAFETY: words 4 and 5 of the layer's record.
                let (wi, wi_colsum) =
                    unsafe { (*lay.add(4) as *const u16, *lay.add(5) as *const f32) };
                let mut t = blk;
                while t < ptasks(mi(2), m, 2 * inter, sp(2)) {
                    ptask::<{ EPI_LN | EPI_GEGLU }>(
                        mi(2), t, sp(2), x, wi, mbuf, null as _, ws, counters, stats_attn,
                        wi_colsum, null as _, m, 2 * inter, d, eps, null, smem, last,
                        core::ptr::null_mut(),
                    );
                    t += nblk;
                }
            }

            // wo_mlp: x += m · Wo_mlpᵀ, row statistics into stats_mlp.
            // SAFETY: word 6 of the layer's record.
            pre(unsafe { *lay.add(6) } as *const u16, d, inter, mi(3), sp(3));
            // SAFETY: as above.
            unsafe { gemm::grid_sync_lean(bar, target(l, 4)) };
            {
                // SAFETY: word 6 of the layer's record.
                let wo_mlp = unsafe { *lay.add(6) } as *const u16;
                let mut t = blk;
                while t < ptasks(mi(3), m, d, sp(3)) {
                    ptask::<{ EPI_RES | EPI_STATS }>(
                        mi(3), t, sp(3), mbuf, wo_mlp, x, x, ws, counters, null, null, stats_mlp,
                        m, d, inter, eps, null, smem, last, core::ptr::null_mut(),
                    );
                    t += nblk;
                }
            }
            l += 1;
        }

        if !head.is_null() {
            // SAFETY: the host's tables (see above); barriers as in the encoder, numbered on.
            unsafe {
                head_phases::<PRE>(
                    x, head, hbuf, n_head, qtype, n_markers, ff, hmis, hsplits, m, eps,
                    ws, counters, bar, bar_base.wrapping_add(5 * n_layers * nblk), smem, last,
                )
            };
        }
    }

    /// u64 words per head layer in the megakernel's `head` table (the host's
    /// weights::HEAD_WORDS): the addresses of in_proj, in_proj_colsum, in_proj_b, out_proj,
    /// out_proj_b, linear1, linear1_colsum, linear1_b, linear2, linear2_b. After the layers' words
    /// come the final norm's γ, the type embeddings, the scorer's lin1, lin1_colsum, lin1_b and
    /// lin2, and lin2's bias (f32 bits).
    const HEAD_WORDS: usize = 10;

    /// The head inside the megakernel (`model` with a `head` table): `GpuHead`'s launches as
    /// phases, the same tasks (`gemm_tile`, `attention_task`, and `norm_add`'s, `gather_rows`'s
    /// and `score`'s rows) and the same tile plans, with a grid barrier before each phase:
    ///
    /// - input: x (the encoder's stream) → hx, the final norm + the type embedding, stats_a.
    /// - each head layer but the last: in_proj (LnBias; clears stats_b), attention (global, one
    ///   key range: `attention`'s arithmetic), out_proj (BiasResStats into stats_b), linear1
    ///   (LnBiasRelu; clears stats_a), linear2 (BiasResStats into stats_a).
    /// - the last, on the marker rows: in_proj on every row (clears stats_b_m; and gathers the
    ///   stream's marker rows into x_m, which nothing writes in this phase), the marker rows of
    ///   qkv into qkv_m, attention for those queries over every key (`attention_rows`), then
    ///   out_proj, linear1 (clears stats_a_m) and linear2 on the K compact rows.
    /// - the scorer: lin1 (LnBiasGelu, x_m → y_m), then `score` per marker.
    ///
    /// `hbuf` holds the head's buffers (the host's forward::HEAD_BUF_WORDS u64): x, qkv, o, f,
    /// stats_a, stats_b, markers, logits, x_m, qkv_m, o_m, f_m, y_m, stats_a_m, stats_b_m.
    /// `hmis` / `hsplits` hold 4 bits per GEMM, as `mis` / `splits`: in_proj, out_proj, linear1,
    /// linear2 (on every row), then out_proj, linear1, linear2 and the scorer's lin1 on the marker
    /// rows; MI 1 or 2 (the host passes 2 for its 128-row shapes: a row's arithmetic depends on
    /// the splits only).
    ///
    /// Barriers: 5·n_head + 4 (1 before the input, 5 per layer but the last, 6 in the last, 2 in
    /// the scorer), every block passing each; the j-th waits for bar_base + (j + 1)·gridDim.x
    /// (`bar_base` here is the encoder's end).
    ///
    /// # Safety
    /// Every thread of every block calls it, in a cooperative launch of 128-thread blocks; the
    /// tables and buffers are the host's (`GpuEncoder::launch_model_head`): n_head ≥ 1, 1 to
    /// MAX_MARKERS markers, rows < m.
    #[device]
    #[allow(clippy::too_many_arguments)]
    unsafe fn head_phases<const PRE: bool>(
        x_enc: *const u16,
        head: *const u64,
        hbuf: *const u64,
        n_head: u32,
        qtype: u32,
        km: u32,
        ff: u32,
        hmis: u32,
        hsplits: u32,
        m: u32,
        eps: f32,
        ws: *mut f32,
        counters: *mut u32,
        bar: *mut u32,
        bar_base: u32,
        smem: *mut u16,
        last: *mut u32,
    ) {
        let tile_halves = attn::BQ * attn::HD;
        // SAFETY: three [64][64] tiles in the caller's buffer.
        let (qs, ks, vs) = unsafe { (smem, smem.add(tile_halves), smem.add(2 * tile_halves)) };
        let (blk, nblk, tid) = (
            thread::blockIdx_x(),
            thread::gridDim_x(),
            thread::threadIdx_x(),
        );
        let lane = (tid % 32) as usize;
        let null = core::ptr::null::<f32>();
        let (d, d3) = (attn::D as u32, 3 * attn::D as u32);
        let eps_h = HEAD_LN_EPS;
        let mi = |g: u32| (hmis >> (4 * g)) & 15;
        let sp = |g: u32| (hsplits >> (4 * g)) & 15;
        // SAFETY (the three): words of the host's tables.
        let hw = |i: usize| unsafe { *head.add(i) };
        let buf = |i: usize| unsafe { *hbuf.add(i) };
        // The buffers, read where they're used (not held in registers across the phases).
        let hx = || buf(0) as *mut u16;
        let hqkv = || buf(1) as *mut u16;
        let ho = || buf(2) as *mut u16;
        let hf = || buf(3) as *mut u16;
        let stats_a = || buf(4) as *mut f32;
        let stats_b = || buf(5) as *mut f32;
        let markers = || buf(6) as *const u32;
        let logits = || buf(7) as *mut f32;
        let x_m = || buf(8) as *mut u16;
        let qkv_m = || buf(9) as *mut u16;
        let o_m = || buf(10) as *mut u16;
        let f_m = || buf(11) as *mut u16;
        let y_m = || buf(12) as *mut u16;
        let stats_a_m = || buf(13) as *mut f32;
        let stats_b_m = || buf(14) as *mut f32;
        let tail = n_head as usize * HEAD_WORDS;
        // Before the next phase: an L2 prefetch (with PRE) of this block's first task's W
        // rows, as in the encoder, for a GEMM on `rows` rows; then the barrier.
        let mut nbar = 0u32;
        let mut sync = |w: *const u16, n: u32, k: u32, rows: u32, g: u32| {
            if PRE && !w.is_null() {
                prefetch_w(w, rows, n, k, mi(g), sp(g));
            }
            nbar += 1;
            // SAFETY: every thread of every block gets here, once per barrier (the caller's).
            unsafe { gemm::grid_sync_lean(bar, bar_base.wrapping_add(nbar * nblk)) };
        };
        let none = core::ptr::null::<u16>();
        // Clears n floats at p, the grid striding.
        let clear = |p: *mut f32, n: u32| {
            let mut i = blk * 128 + tid;
            while i < n {
                // SAFETY: the caller's n floats.
                unsafe { *p.add(i as usize) = 0.0 };
                i += nblk * 128;
            }
        };

        // The input: the final norm and the type embedding, a warp per row.
        sync(none, 0, 0, 0, 0);
        {
            let (gamma, te) = (hw(tail) as *const f32, hw(tail + 1) as *const f32);
            let mut row = blk * 4 + tid / 32;
            while row < m {
                // SAFETY: row < m, the rows of x_enc and hx (2m statistics); the type embedding
                // qtype is a D-long row of the table (the host checks), 16-byte aligned.
                unsafe {
                    norm_add_row(
                        x_enc as *const f16,
                        gamma,
                        te.add(qtype as usize * D),
                        eps,
                        hx() as *mut f16,
                        stats_a(),
                        row as usize,
                        lane,
                    )
                };
                row += nblk * 4;
            }
        }

        let mut l = 0u32;
        while l < n_head {
            let lw = l as usize * HEAD_WORDS;
            let w16 = |i: usize| hw(lw + i) as *const u16;
            let w32 = |i: usize| hw(lw + i) as *const f32;
            let last_layer = l + 1 == n_head;

            // in_proj on every row: hx → hqkv; clears the statistics out_proj adds into.
            sync(w16(0), d3, d, m, 0);
            match last_layer {
                true => clear(stats_b_m(), 2 * km),
                false => clear(stats_b(), 2 * m),
            }
            gemm_phase::<{ EPI_LN | EPI_BIAS }>(
                mi(0), sp(0), hx(), w16(0), hqkv(), none, ws, counters, stats_a(), w32(1),
                null as _, m, d3, d, eps_h, w32(2), smem, last,
            );
            if last_layer {
                // The stream's marker rows (final since the layer before).
                let mut i = blk * 4 + tid / 32;
                while i < km {
                    // SAFETY: markers holds km rows < m of hx; x_m has km rows; a warp per row.
                    unsafe {
                        gather_row(
                            hx(),
                            D,
                            x_m(),
                            *markers().add(i as usize) as usize,
                            i as usize,
                            lane,
                        )
                    };
                    i += nblk * 4;
                }
                // The marker rows of qkv.
                sync(none, 0, 0, 0, 0);
                let mut i = blk * 4 + tid / 32;
                while i < km {
                    // SAFETY: as above, rows of 3·D.
                    unsafe {
                        gather_row(
                            hqkv(),
                            3 * D,
                            qkv_m(),
                            *markers().add(i as usize) as usize,
                            i as usize,
                            lane,
                        )
                    };
                    i += nblk * 4;
                }
            }

            // Attention, global, one key range per (64 queries, head): every row's queries, or
            // the marker rows' (qkv_m's).
            sync(none, 0, 0, 0, 0);
            {
                let (q, nq, o) = match last_layer {
                    true => (qkv_m(), km, o_m()),
                    false => (hqkv(), m, ho()),
                };
                let mut t = blk;
                while t < nq.div_ceil(attn::BQ as u32) * attn::HEADS as u32 {
                    attention_task::<false>(
                        core::ptr::null(),
                        hqkv(),
                        q,
                        nq,
                        o,
                        m,
                        0,
                        (t / attn::HEADS as u32) * attn::BQ as u32,
                        t % attn::HEADS as u32,
                        0,
                        1,
                        ws,
                        counters,
                        last,
                        qs,
                        ks,
                        vs,
                    );
                    t += nblk;
                }
            }

            // The rest on every row, or the marker rows (GEMMs 4-6).
            let (rows, x, o, f, sa, sb, g0) = match last_layer {
                true => (km, x_m(), o_m(), f_m(), stats_a_m(), stats_b_m(), 4),
                false => (m, hx(), ho(), hf(), stats_a(), stats_b(), 1),
            };
            // out_proj: x += o · Wᵀ + b, statistics into sb.
            sync(w16(3), d, d, rows, g0);
            gemm_phase::<{ EPI_BIAS | EPI_RES | EPI_STATS }>(
                mi(g0), sp(g0), o, w16(3), x, x, ws, counters, null, null, sb, rows, d, d, eps_h,
                w32(4), smem, last,
            );
            // linear1: f = ReLU(LN(x) · Wᵀ + b); clears sa.
            sync(w16(5), ff, d, rows, g0 + 1);
            clear(sa, 2 * rows);
            gemm_phase::<{ EPI_LN | EPI_BIAS | EPI_RELU }>(
                mi(g0 + 1), sp(g0 + 1), x, w16(5), f, none, ws, counters, sb, w32(6), null as _,
                rows, ff, d, eps_h, w32(7), smem, last,
            );
            // linear2: x += f · Wᵀ + b, statistics into sa.
            sync(w16(8), d, ff, rows, g0 + 2);
            gemm_phase::<{ EPI_BIAS | EPI_RES | EPI_STATS }>(
                mi(g0 + 2), sp(g0 + 2), f, w16(8), x, x, ws, counters, null, null, sa, rows, d,
                ff, eps_h, w32(9), smem, last,
            );
            l += 1;
        }

        // The scorer on the marker rows: y_m = GELU(LN(x_m) · lin1ᵀ + b), then the logits.
        let lin1 = hw(tail + 2) as *const u16;
        sync(lin1, d, d, km, 7);
        gemm_phase::<{ EPI_LN | EPI_BIAS | EPI_GELU }>(
            mi(7), sp(7), x_m(), lin1, y_m(), none, ws, counters, stats_a_m(),
            hw(tail + 3) as *const f32, null as _, km, d, d, eps_h, hw(tail + 4) as *const f32,
            smem, last,
        );
        sync(none, 0, 0, 0, 0);
        let (lin2, b) = (hw(tail + 5) as *const f16, f32::from_bits(hw(tail + 6) as u32));
        let mut i = blk * 4 + tid / 32;
        while i < km {
            // SAFETY: y_m has km rows of D; lin2 is D values; logits km; a warp per marker.
            unsafe {
                score_row(
                    (y_m() as *const f16).add(i as usize * D),
                    lin2,
                    b,
                    logits().add(i as usize),
                    lane,
                )
            };
            i += nblk * 4;
        }
    }

    /// `nn.LayerNorm`'s default eps, the head's (the host's forward::HEAD_LN_EPS).
    const HEAD_LN_EPS: f32 = 1e-5;

    /// Every task of one GEMM phase of the megakernel (`gemm_tile` with epilogue EPI, tiles of
    /// 32·mi rows, `splits` ways), the grid striding over them. Every thread of the block runs
    /// it; the arguments are `gemm_tile`'s.
    #[device]
    #[allow(clippy::too_many_arguments)]
    fn gemm_phase<const EPI: u32>(
        mi: u32,
        splits: u32,
        a: *const u16,
        w: *const u16,
        c: *mut u16,
        res: *const u16,
        ws: *mut f32,
        counters: *mut u32,
        stats_in: *const f32,
        colsum: *const f32,
        stats_out: *mut f32,
        m: u32,
        n: u32,
        k: u32,
        eps: f32,
        bias: *const f32,
        smem: *mut u16,
        last: *mut u32,
    ) {
        let null = core::ptr::null::<f32>();
        let mut t = thread::blockIdx_x();
        while t < (n / 64) * m.div_ceil(32 * mi) * splits {
            let tile = gemm::Tile::of_task(t, n / 64, splits);
            match mi {
                1 => gemm_tile::<1, 2, 4, 2, PST, EPI>(
                    tile, a, w, c, res, ws, counters, stats_in, colsum, stats_out, m, n, k, eps,
                    null, bias, smem, last, core::ptr::null_mut(),
                ),
                _ => gemm_tile::<2, 2, 4, 2, PST, EPI>(
                    tile, a, w, c, res, ws, counters, stats_in, colsum, stats_out, m, n, k, eps,
                    null, bias, smem, last, core::ptr::null_mut(),
                ),
            }
            t += thread::gridDim_x();
        }
    }

    /// An L2 prefetch (`prefetch.global.L2`) of the W rows of this block's first task (task
    /// blockIdx.x) of an m × n, k-deep GEMM phase in tiles of code `code` (see `ptile`) split
    /// `splits` ways: its BN rows over its K range, one 64-byte step per thread at a time. Weights
    /// don't depend on the phase before, so this can run before the barrier into the phase; a
    /// prefetch has no effect on memory, so it changes no result. Nothing if the block has no
    /// task.
    #[device]
    fn prefetch_w(w: *const u16, m: u32, n: u32, k: u32, code: u32, splits: u32) {
        let blk = thread::blockIdx_x();
        if blk >= ptasks(code, m, n, splits) {
            return;
        }
        let bn = ptile(code).1;
        let tile = ptile_of(code, blk, m, n, splits);
        let (kt0, kt1) = gemm::k_range(k, tile);
        let mut i = thread::threadIdx_x();
        while i < bn * (kt1 - kt0) {
            let row = tile.bx * bn + i % bn;
            let col = (kt0 + i / bn) * gemm::BK;
            // SAFETY: row < n and col < k: inside w ([n, k]); a prefetch neither faults nor
            // writes.
            unsafe {
                cuda_device::ptx_asm!("prefetch.global.L2 [%0];",
                    in("l") w.add(row as usize * k as usize + col as usize))
            };
            i += 128;
        }
    }

    // -----------------------------------------------------------------------------------------
    // The tensor-core GEMM (see gemm.rs), with fused epilogues:
    //
    // - rope:     c = a · wᵀ, then RoPE on the q and k thirds of c (qkv): the weights' q and k
    //             rows are permuted (weights::permute_rope) so that each head's output columns
    //             2i and 2i + 1, which a thread holds as a pair, are its dimensions i and i + 32,
    //             a rotation pair; `rope` is the [position][32] table of (cos, sin), and row r is
    //             position r.
    // - lnrope:   LayerNorm first, with γ folded into w and colsum[j] = Σₖ w[j, k]:
    //             LN(a) · wᵀ = rstd · (a · wᵀ − mean · colsum). The row statistics (Σa, Σa² per
    //             row, `stats_in`) come from the GEMM that wrote a (resstats). Then RoPE.
    // - lngeglu:  LayerNorm as in lnrope, then GeGLU: c[r, j] = GELU(input) · gate, over weights interleaved so that
    //             each warp's n8 fragments 2q and 2q + 1 are the same 8 input and gate columns
    //             (weights::interleave_geglu). c is [m, n/2].
    // - resstats: c = a · wᵀ + res (`res` may alias c), and each output row's Σ and Σ² (of the
    //             stored f16 values) are added to `stats_out`, which must be zero beforehand.
    //
    // The head's GEMMs (LayerNorms with a bias, folded too: b' = b + W·β, see prep):
    // - lnbias:       LayerNorm, + bias (in_proj).
    // - lnbiasrelu:   LayerNorm, + bias, ReLU (linear1).
    // - lnbiasgelu:   LayerNorm, + bias, GELU (the scorer's first linear).
    // - biasresstats: + bias, then resstats (out_proj, linear2).
    //
    // Any GEMM can also clear `zero_len` floats at `zero` (the statistics buffer the next
    // resstats GEMM accumulates into). Pointers an epilogue doesn't use may be null.

    /// The persistent kernels' GEMM pipeline stages (gemm::mainloop) for the 64-column tiles, and
    /// for GLiDE's 128 × 128 tile; and their shared buffer (u16): attention's three 64 × 64
    /// tiles, or the biggest GEMM tile's stages. Julia-1's builds keep two stages in a static
    /// buffer (24 KiB). GLiDE's take 4 stages (3 for 128 × 128, as the per-step kernels): 48 KiB,
    /// in dynamic shared memory (past the 48 KiB static limit with LAST), two blocks per SM.
    #[cfg(not(feature = "glide"))]
    const PST: u32 = 2;
    #[cfg(feature = "glide")]
    const PST: u32 = 4;
    #[cfg(feature = "glide")]
    const PST_WIDE: u32 = 3;
    const PSMEM: usize = {
        let (at, gm) = (3 * attn::BQ * attn::HD, gemm::smem_halves(128, 64, PST as usize));
        let m = if at > gm { at } else { gm };
        #[cfg(feature = "glide")]
        let m = {
            let w = gemm::smem_halves(128, 128, PST_WIDE as usize);
            if w > m { w } else { m }
        };
        m
    };

    /// The tile of a persistent GEMM phase's tile code (`mis`' nibbles, BM·BN/2048): 1, 2 and 4
    /// are 32·code × 64 (4 warps of 16·code × 32), 8 is 128 × 128 (4 warps of 64 × 64; GLiDE's
    /// builds). Rows, then columns.
    #[inline(always)]
    fn ptile(code: u32) -> (u32, u32) {
        if code == 8 { (128, 128) } else { (32 * code, 64) }
    }

    /// Task `t`'s tile in a persistent GEMM phase (code `code`, an m × n output, `splits` ways):
    /// in grouped order in GLiDE's builds (`Tile::of_task_grouped`: its W is far bigger than the
    /// A500's L2, and row-major tasks read it from DRAM once per row tile), row-major in
    /// Julia-1's.
    #[inline(always)]
    fn ptile_of(code: u32, t: u32, m: u32, n: u32, splits: u32) -> gemm::Tile {
        let (bm, bn) = ptile(code);
        #[cfg(feature = "glide")]
        let tile = gemm::Tile::of_task_grouped(t, n / bn, m.div_ceil(bm), splits);
        #[cfg(not(feature = "glide"))]
        let tile = {
            let _ = (m, bm);
            gemm::Tile::of_task(t, n / bn, splits)
        };
        tile
    }

    /// The tasks of a persistent GEMM phase: tiles (code `code`, see `ptile`) of an m × n output,
    /// `splits` ways.
    #[inline(always)]
    fn ptasks(code: u32, m: u32, n: u32, splits: u32) -> u32 {
        let (bm, bn) = ptile(code);
        (n / bn) * m.div_ceil(bm) * splits
    }

    /// Task `t` of a persistent GEMM phase (tile code `code`, `splits` ways): `gemm_tile` with
    /// epilogue EPI and the code's tile; the other arguments are `gemm_tile`'s. Inlined, so a
    /// phase's code is what its match over gemm_tile calls was.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn ptask<const EPI: u32>(
        code: u32,
        t: u32,
        splits: u32,
        a: *const u16,
        w: *const u16,
        c: *mut u16,
        res: *const u16,
        ws: *mut f32,
        counters: *mut u32,
        stats_in: *const f32,
        colsum: *const f32,
        stats_out: *mut f32,
        m: u32,
        n: u32,
        k: u32,
        eps: f32,
        rope: *const f32,
        smem: *mut u16,
        last: *mut u32,
        tp: *mut u64,
    ) {
        let null = core::ptr::null::<f32>();
        let tile = ptile_of(code, t, m, n, splits);
        match code {
            1 => gemm_tile::<1, 2, 4, 2, PST, EPI>(
                tile, a, w, c, res, ws, counters, stats_in, colsum, stats_out, m, n, k, eps, rope,
                null, smem, last, tp,
            ),
            #[cfg(feature = "glide")]
            4 => gemm_tile::<4, 2, 4, 2, PST, EPI>(
                tile, a, w, c, res, ws, counters, stats_in, colsum, stats_out, m, n, k, eps, rope,
                null, smem, last, tp,
            ),
            #[cfg(feature = "glide")]
            8 => gemm_tile::<4, 2, 8, 2, PST_WIDE, EPI>(
                tile, a, w, c, res, ws, counters, stats_in, colsum, stats_out, m, n, k, eps, rope,
                null, smem, last, tp,
            ),
            _ => gemm_tile::<2, 2, 4, 2, PST, EPI>(
                tile, a, w, c, res, ws, counters, stats_in, colsum, stats_out, m, n, k, eps, rope,
                null, smem, last, tp,
            ),
        }
    }

    const EPI_RES: u32 = 1;
    const EPI_GEGLU: u32 = 2;
    const EPI_LN: u32 = 4;
    const EPI_STATS: u32 = 8;
    const EPI_ROPE: u32 = 16;
    const EPI_BIAS: u32 = 32;
    const EPI_RELU: u32 = 64;
    const EPI_GELU: u32 = 128;

    /// One output tile of `c = epilogue(a · wᵀ)` for `tile`, through the shared buffer `smem` (at
    /// least `gemm::smem_halves(BM, BN, ST)` u16) and the shared u32 `last`: the body of the gemm_*
    /// kernels, and a task of the layer kernel. Every thread of the block runs it. With split-K,
    /// only the last block of a tile to finish runs the epilogue. `tp`: the task's profile words
    /// (prof::task_words; the epilogue's end is stamped by the next task's start or
    /// prof::task_flush), or null. (A #[device] function, not a macro: #[kernel] rewrites the
    /// #[unroll]s in its own body, but not inside a macro call.)
    #[device]
    #[allow(clippy::too_many_arguments)]
    fn gemm_tile<const MI: usize, const WR: u32, const NJ: usize, const WC: u32, const ST: u32, const EPI: u32>(
        tile: gemm::Tile,
        a: *const u16,
        w: *const u16,
        c: *mut u16,
        res: *const u16,
        ws: *mut f32,
        counters: *mut u32,
        stats_in: *const f32,
        colsum: *const f32,
        stats_out: *mut f32,
        m: u32,
        n: u32,
        k: u32,
        eps: f32,
        rope: *const f32,
        bias: *const f32,
        smem: *mut u16,
        last: *mut u32,
        tp: *mut u64,
    ) {
        let tid = thread::threadIdx_x();
        // SAFETY (the prof calls): tp is null or prof::task_words's (the caller's).
        unsafe { prof::task_start(tp) };
        let mut acc = [[[0f32; 4]; NJ]; MI];
        gemm::mainloop::<MI, WR, NJ, WC, ST>(&mut acc, a, w, m, k, tile, smem, tp);
        unsafe { prof::task_part(tp, prof::KLOOP) };
        // SAFETY: the caller sizes ws and zeroes counters for split-K.
        let full = unsafe { gemm::split_reduce::<MI, WR, NJ, WC>(&mut acc, ws, counters, tile, last) };
        unsafe { prof::task_reduced(tp, full) };
        if !full {
            // A split that isn't the tile's last: the last one runs the epilogue.
            return;
        }
        // The epilogue's loops live here: #[unroll] works only in kernels and #[device]
        // functions, and LLVM won't inline a #[device] function this large.
        //
        // In two passes over the thread's row halves, a group of them at a time, so that the
        // group's global loads are all in flight together instead of each row half's waiting
        // behind the previous one's stores (which go through raw pointers, so the compiler must
        // assume they alias what comes next): every load, then per row half the arithmetic, the
        // stores and the statistics.
        //
        // The arithmetic is spelled out (gemm::fma / fmul / fadd / fneg, inline PTX) instead of
        // left to LLVM, which contracts a multiply and an add into an fma only within a basic
        // block, so that which pairs it fuses (and so the rounding) would follow this code's
        // layout. It is, op for op, what LLVM made of the earlier one-row-half-at-a-time
        // epilogue, so the results are the same bit for bit (gelu and ln_stats, self-contained,
        // are left to LLVM as before).
        let (lane, warp) = (tid & 31, tid >> 5);
        let r0 = tile.by * 16 * MI as u32 * WR + (warp / WC) * 16 * MI as u32 + (lane >> 2);
        // The (packed) W row, i.e. output column, of this warp's first column and of this
        // thread's fragment j = 0.
        let wcol = tile.bx * 8 * NJ as u32 * WC + (warp % WC) * 8 * NJ as u32;
        let cw = wcol + (lane & 3) * 2;

        // What depends on the column only, once: the column sums and the bias.
        let mut colsums = [[0f32; 2]; NJ];
        if (EPI & EPI_LN) != 0 {
            #[unroll]
            for j in 0..NJ {
                let col = (cw + j as u32 * 8) as usize;
                // SAFETY: colsum has n values and col + 1 < n.
                colsums[j] = unsafe { [*colsum.add(col), *colsum.add(col + 1)] };
            }
        }
        let mut biases = [[0f32; 2]; NJ];
        if (EPI & EPI_BIAS) != 0 {
            #[unroll]
            for j in 0..NJ {
                let col = (cw + j as u32 * 8) as usize;
                // SAFETY: bias has n values and col + 1 < n.
                biases[j] = unsafe { [*bias.add(col), *bias.add(col + 1)] };
            }
        }
        // q and k are the first two thirds of qkv; a warp's 8·NJ (≤ 64, aligned) columns lie in
        // one 64-column head, so this is the same for the warp.
        let rotate = (EPI & EPI_ROPE) != 0 && cw < 2 * (n / 3);
        // Two groups of `per` 16-row pieces (2·per row halves) each: half the tile in each,
        // except with the residual for MI = 2 (the whole tile in the first: its 16 pairs are
        // the loads most worth overlapping; for the other epilogues it costs the layer kernel a
        // register, over 228). (A loop over MI groups isn't unrolled for MI = 4, and its
        // state, all live, costs it 30-100 registers.)
        let per = if (EPI & EPI_RES) == 0 || MI == 4 || NJ == 8 {
            MI.div_ceil(2)
        } else {
            2
        };
        let mut lns = [[[0f32; 2]; 2]; MI];
        let mut rots = [[[[0f32; 2]; NJ]; 2]; MI];
        let mut ress = [[[0u32; NJ]; 2]; MI];
        #[unroll]
        for g in 0..2usize {
            // Loads, per row half: the LayerNorm (mean, rstd), RoPE's (cos, sin) per fragment,
            // and the residual pairs.
            #[unroll]
            for i in 0..MI {
                #[unroll]
                for h in 0..2usize {
                    let r = r0 + i as u32 * 16 + h as u32 * 8;
                    if i / per == g && r < m {
                        if (EPI & EPI_LN) != 0 {
                            // SAFETY: stats_in has 2m values and r < m.
                            let (mean, rstd) = unsafe { gemm::ln_stats(stats_in, r, k, eps) };
                            lns[i][h] = [mean, rstd];
                        }
                        // (64-column warps load the table where they use it instead: the
                        // prefetched values, NJ = 8 pairs per row half, don't fit in registers
                        // beside the 128 accumulators.)
                        if rotate && NJ != 8 {
                            let pair = ((cw % 64) / 2) as usize;
                            #[unroll]
                            for j in 0..NJ {
                                // SAFETY: the table has (cos, sin) for 32 pairs of at least m
                                // positions (the host checks), and r < m.
                                rots[i][h][j] = unsafe {
                                    let t = rope.add((r as usize * 32 + pair + 4 * j) * 2);
                                    [*t, *t.add(1)]
                                };
                            }
                        }
                        if (EPI & EPI_RES) != 0 && (EPI & EPI_GEGLU) == 0 {
                            #[unroll]
                            for j in 0..NJ {
                                let idx = r as usize * n as usize + (cw + j as u32 * 8) as usize;
                                // SAFETY: res is [m, n] like c. It may alias c: this thread
                                // reads only the pairs it writes itself (each (r, column pair)
                                // has one owner), each before it stores it: a group's loads
                                // all come before its stores.
                                ress[i][h][j] = unsafe { *(res.add(idx) as *const u32) };
                            }
                        }
                    }
                }
            }

            // Per row half: the arithmetic, the stores, the statistics.
            #[unroll]
            for i in 0..MI {
                #[unroll]
                for h in 0..2usize {
                    let r = r0 + i as u32 * 16 + h as u32 * 8;
                    if i / per == g {
                        let (mut s, mut s2) = (0f32, 0f32);
                        if r < m {
                            let mut v = [[0f32; 2]; NJ];
                            #[unroll]
                            for j in 0..NJ {
                                v[j] = [acc[i][j][2 * h], acc[i][j][2 * h + 1]];
                            }
                            // rstd · (v − mean · colsum) (+ bias): the product rounded first,
                            // then the bias added, in the first row half of lnbias / lnbiasrelu
                            // and everywhere in lnbiasgelu; one fma elsewhere (as before).
                            let fused_bias = (EPI & EPI_BIAS) != 0
                                && (EPI & EPI_GELU) == 0
                                && !(i == 0 && h == 0);
                            if (EPI & EPI_LN) != 0 {
                                let [mean, rstd] = lns[i][h];
                                #[unroll]
                                for j in 0..NJ {
                                    #[unroll]
                                    for e in 0..2usize {
                                        let t = gemm::fma(-mean, colsums[j][e], v[j][e]);
                                        v[j][e] = if fused_bias {
                                            gemm::fma(rstd, t, biases[j][e])
                                        } else {
                                            gemm::fmul(rstd, t)
                                        };
                                    }
                                }
                            }
                            if (EPI & EPI_BIAS) != 0 && !((EPI & EPI_LN) != 0 && fused_bias) {
                                #[unroll]
                                for j in 0..NJ {
                                    #[unroll]
                                    for e in 0..2usize {
                                        v[j][e] = gemm::fadd(v[j][e], biases[j][e]);
                                    }
                                }
                            }
                            if (EPI & EPI_RELU) != 0 {
                                #[unroll]
                                for j in 0..NJ {
                                    v[j] = [v[j][0].max(0.0), v[j][1].max(0.0)];
                                }
                            }
                            if (EPI & EPI_GELU) != 0 {
                                #[unroll]
                                for j in 0..NJ {
                                    v[j] = [gemm::gelu(v[j][0]), gemm::gelu(v[j][1])];
                                }
                            }
                            if rotate {
                                #[unroll]
                                for j in 0..NJ {
                                    let [cs, sn] = if NJ == 8 {
                                        // SAFETY: as the prefetch above.
                                        unsafe {
                                            let pair = ((cw % 64) / 2) as usize;
                                            let t = rope.add((r as usize * 32 + pair + 4 * j) * 2);
                                            [*t, *t.add(1)]
                                        }
                                    } else {
                                        rots[i][h][j]
                                    };
                                    // julia-rs: x1·c − x2·s, x2·c + x1·s (x1 = dim i, x2 = i + 32).
                                    let [x1, x2] = v[j];
                                    v[j] = [
                                        gemm::fma(x1, cs, gemm::fneg(gemm::fmul(x2, sn))),
                                        gemm::fma(x2, cs, gemm::fmul(x1, sn)),
                                    ];
                                }
                            }
                            if (EPI & EPI_GEGLU) != 0 {
                                // Packed rows 16g + 8s + e: output column 8g + e (s = 0 the
                                // GELU input, 1 the gate; prep::interleave_geglu).
                                let c0 = wcol / 2 + (lane & 3) * 2;
                                #[unroll]
                                for q in 0..4usize {
                                    if q >= NJ / 2 {
                                        continue;
                                    }
                                    let (x, gate) = (v[2 * q], v[2 * q + 1]);
                                    let out = gemm::pack(
                                        gemm::fmul(gemm::gelu(x[0]), gate[0]),
                                        gemm::fmul(gemm::gelu(x[1]), gate[1]),
                                    );
                                    let idx = r as usize * (n / 2) as usize
                                        + (c0 + q as u32 * 8) as usize;
                                    // SAFETY: r < m and the column < n/2; 4-byte aligned (even
                                    // column); each (r, column pair) has one owner.
                                    unsafe { *(c.add(idx) as *mut u32) = out };
                                }
                            } else {
                                #[unroll]
                                for j in 0..NJ {
                                    let (mut lo, mut hi) = (v[j][0], v[j][1]);
                                    if (EPI & EPI_RES) != 0 {
                                        let (x, y) = gemm::unpack(ress[i][h][j]);
                                        lo = gemm::fadd(lo, x);
                                        hi = gemm::fadd(hi, y);
                                    }
                                    let packed = gemm::pack(lo, hi);
                                    let idx =
                                        r as usize * n as usize + (cw + j as u32 * 8) as usize;
                                    // SAFETY: r < m and the column < n; 4-byte aligned (even
                                    // column); each (r, column pair) has one owner. If res
                                    // aliases c, this thread has loaded this pair already.
                                    unsafe { *(c.add(idx) as *mut u32) = packed };
                                    if (EPI & EPI_STATS) != 0 {
                                        // Σ and Σ² of the stored values: x·x + y·y as one fma
                                        // over a rounded y·y; the first pair's (x + y) + 0 and
                                        // x·x + y·y (as before).
                                        let (x, y) = gemm::unpack(packed);
                                        let q = gemm::fma(x, x, gemm::fmul(y, y));
                                        if j == 0 {
                                            s = gemm::fadd(gemm::fadd(x, y), 0.0);
                                            s2 = q;
                                        } else {
                                            s = gemm::fadd(s, gemm::fadd(x, y));
                                            s2 = gemm::fadd(s2, q);
                                        }
                                    }
                                }
                            }
                        }
                        if (EPI & EPI_STATS) != 0 && (EPI & EPI_GEGLU) == 0 {
                            // The 4 lanes of a row hold its 8·NJ columns of this warp.
                            // SAFETY: the whole warp is here (`r < m` only guards the stores).
                            unsafe {
                                s = gemm::fadd(s, gemm::shfl_xor(s, 1));
                                s2 = gemm::fadd(s2, gemm::shfl_xor(s2, 1));
                                s = gemm::fadd(s, gemm::shfl_xor(s, 2));
                                s2 = gemm::fadd(s2, gemm::shfl_xor(s2, 2));
                            }
                            if r < m && (lane & 3) == 0 {
                                // SAFETY: stats_out has 2m values and r < m.
                                unsafe {
                                    gemm::red_add(stats_out.add(2 * r as usize), s);
                                    gemm::red_add(stats_out.add(2 * r as usize + 1), s2);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// The kernel's dynamic shared memory as a generic pointer: DynamicSharedArray hands out a
    /// shared-space one, which the device functions' generic pointer parameters don't take; the
    /// integer cast converts it (`cvta.shared`).
    #[inline(always)]
    fn dyn_smem() -> *mut u16 {
        DynamicSharedArray::<u16, 128>::get() as usize as *mut u16
    }

    /// gemm_{shape}_{epilogue}(a, w, c, res, ws, counters, stats_in, colsum, stats_out, zero,
    /// zero_len, m, n, k, eps, rope, bias): grid (n/BN, ⌈m/BM⌉, splits), 32·WR·WC threads, and
    /// `gemm::smem_halves(BM, BN, ST)` u16 of dynamic shared memory (the host's
    /// `Shape::smem_bytes`). Arguments: MI, WR, NJ, WC, ST (gemm::mainloop), the epilogue.
    macro_rules! gemm {
        ($name:ident, $mi:literal, $wr:literal, $nj:literal, $wc:literal, $st:literal, $epi:expr) => {
            #[kernel]
            pub fn $name(
                a: *const u16,
                w: *const u16,
                c: *mut u16,
                res: *const u16,
                ws: *mut f32,
                counters: *mut u32,
                stats_in: *const f32,
                colsum: *const f32,
                stats_out: *mut f32,
                zero: *mut f32,
                zero_len: u32,
                m: u32,
                n: u32,
                k: u32,
                eps: f32,
                rope: *const f32,
                bias: *const f32,
            ) {
                static mut LAST: SharedArray<u32, 1, 4> = SharedArray::UNINIT;
                let (smem, last) = (dyn_smem(), core::ptr::addr_of_mut!(LAST) as *mut u32);
                let tid = thread::threadIdx_x();
                let nt = 32 * $wr * $wc;
                let flat = (thread::blockIdx_z() * thread::gridDim_y() + thread::blockIdx_y())
                    * thread::gridDim_x()
                    + thread::blockIdx_x();
                let mut zi = flat * nt + tid;
                while zi < zero_len {
                    // SAFETY: zi < zero_len, the host's length for `zero`.
                    unsafe { *zero.add(zi as usize) = 0.0 };
                    zi += thread::gridDim_x() * thread::gridDim_y() * thread::gridDim_z() * nt;
                }
                // A const, not `$epi` inline: #[kernel] re-tokenizes the body, so `A | B` pasted
                // into an expression could parse differently.
                const EPI: u32 = $epi;
                gemm_tile::<$mi, $wr, $nj, $wc, $st, EPI>(
                    gemm::Tile::of_block(),
                    a,
                    w,
                    c,
                    res,
                    ws,
                    counters,
                    stats_in,
                    colsum,
                    stats_out,
                    m,
                    n,
                    k,
                    eps,
                    rope,
                    bias,
                    smem,
                    last,
                    core::ptr::null_mut(),
                );
            }
        };
    }
    gemm!(gemm_32_rope, 1, 2, 4, 2, 4, EPI_ROPE);
    gemm!(gemm_32_lnrope, 1, 2, 4, 2, 4, EPI_LN | EPI_ROPE);
    gemm!(gemm_32_lngeglu, 1, 2, 4, 2, 4, EPI_LN | EPI_GEGLU);
    gemm!(gemm_32_resstats, 1, 2, 4, 2, 4, EPI_RES | EPI_STATS);
    gemm!(gemm_32_lnbias, 1, 2, 4, 2, 4, EPI_LN | EPI_BIAS);
    gemm!(gemm_32_lnbiasrelu, 1, 2, 4, 2, 4, EPI_LN | EPI_BIAS | EPI_RELU);
    gemm!(gemm_32_lnbiasgelu, 1, 2, 4, 2, 4, EPI_LN | EPI_BIAS | EPI_GELU);
    gemm!(gemm_32_biasresstats, 1, 2, 4, 2, 4, EPI_BIAS | EPI_RES | EPI_STATS);
    gemm!(gemm_64_rope, 2, 2, 4, 2, 4, EPI_ROPE);
    gemm!(gemm_64_lnrope, 2, 2, 4, 2, 4, EPI_LN | EPI_ROPE);
    gemm!(gemm_64_lngeglu, 2, 2, 4, 2, 4, EPI_LN | EPI_GEGLU);
    gemm!(gemm_64_resstats, 2, 2, 4, 2, 4, EPI_RES | EPI_STATS);
    gemm!(gemm_64_lnbias, 2, 2, 4, 2, 4, EPI_LN | EPI_BIAS);
    gemm!(gemm_64_lnbiasrelu, 2, 2, 4, 2, 4, EPI_LN | EPI_BIAS | EPI_RELU);
    gemm!(gemm_64_lnbiasgelu, 2, 2, 4, 2, 4, EPI_LN | EPI_BIAS | EPI_GELU);
    gemm!(gemm_64_biasresstats, 2, 2, 4, 2, 4, EPI_BIAS | EPI_RES | EPI_STATS);
    gemm!(gemm_128_rope, 4, 2, 4, 2, 4, EPI_ROPE);
    gemm!(gemm_128_lnrope, 4, 2, 4, 2, 4, EPI_LN | EPI_ROPE);
    gemm!(gemm_128_lngeglu, 4, 2, 4, 2, 4, EPI_LN | EPI_GEGLU);
    gemm!(gemm_128_resstats, 4, 2, 4, 2, 4, EPI_RES | EPI_STATS);
    gemm!(gemm_128_lnbias, 4, 2, 4, 2, 4, EPI_LN | EPI_BIAS);
    gemm!(gemm_128_lnbiasrelu, 4, 2, 4, 2, 4, EPI_LN | EPI_BIAS | EPI_RELU);
    gemm!(gemm_128_lnbiasgelu, 4, 2, 4, 2, 4, EPI_LN | EPI_BIAS | EPI_GELU);
    gemm!(gemm_128_biasresstats, 4, 2, 4, 2, 4, EPI_BIAS | EPI_RES | EPI_STATS);
    gemm!(gemm_128w8_rope, 2, 4, 4, 2, 4, EPI_ROPE);
    gemm!(gemm_128w8_lnrope, 2, 4, 4, 2, 4, EPI_LN | EPI_ROPE);
    gemm!(gemm_128w8_lngeglu, 2, 4, 4, 2, 4, EPI_LN | EPI_GEGLU);
    gemm!(gemm_128w8_resstats, 2, 4, 4, 2, 4, EPI_RES | EPI_STATS);
    gemm!(gemm_128w8_lnbias, 2, 4, 4, 2, 4, EPI_LN | EPI_BIAS);
    gemm!(gemm_128w8_lnbiasrelu, 2, 4, 4, 2, 4, EPI_LN | EPI_BIAS | EPI_RELU);
    gemm!(gemm_128w8_lnbiasgelu, 2, 4, 4, 2, 4, EPI_LN | EPI_BIAS | EPI_GELU);
    gemm!(gemm_128w8_biasresstats, 2, 4, 4, 2, 4, EPI_BIAS | EPI_RES | EPI_STATS);
    gemm!(gemm_128x128_rope, 4, 2, 8, 2, 3, EPI_ROPE);
    gemm!(gemm_128x128_lnrope, 4, 2, 8, 2, 3, EPI_LN | EPI_ROPE);
    gemm!(gemm_128x128_lngeglu, 4, 2, 8, 2, 3, EPI_LN | EPI_GEGLU);
    gemm!(gemm_128x128_resstats, 4, 2, 8, 2, 3, EPI_RES | EPI_STATS);
    gemm!(gemm_128x128_lnbias, 4, 2, 8, 2, 3, EPI_LN | EPI_BIAS);
    gemm!(gemm_128x128_lnbiasrelu, 4, 2, 8, 2, 3, EPI_LN | EPI_BIAS | EPI_RELU);
    gemm!(gemm_128x128_lnbiasgelu, 4, 2, 8, 2, 3, EPI_LN | EPI_BIAS | EPI_GELU);
    gemm!(gemm_128x128_biasresstats, 4, 2, 8, 2, 3, EPI_BIAS | EPI_RES | EPI_STATS);
    gemm!(gemm_128x128w8_rope, 4, 2, 4, 4, 3, EPI_ROPE);
    gemm!(gemm_128x128w8_lnrope, 4, 2, 4, 4, 3, EPI_LN | EPI_ROPE);
    gemm!(gemm_128x128w8_lngeglu, 4, 2, 4, 4, 3, EPI_LN | EPI_GEGLU);
    gemm!(gemm_128x128w8_resstats, 4, 2, 4, 4, 3, EPI_RES | EPI_STATS);
    gemm!(gemm_128x128w8_lnbias, 4, 2, 4, 4, 3, EPI_LN | EPI_BIAS);
    gemm!(gemm_128x128w8_lnbiasrelu, 4, 2, 4, 4, 3, EPI_LN | EPI_BIAS | EPI_RELU);
    gemm!(gemm_128x128w8_lnbiasgelu, 4, 2, 4, 4, 3, EPI_LN | EPI_BIAS | EPI_GELU);
    gemm!(gemm_128x128w8_biasresstats, 4, 2, 4, 4, 3, EPI_BIAS | EPI_RES | EPI_STATS);
    gemm!(gemm_256x128_rope, 4, 4, 8, 2, 3, EPI_ROPE);
    gemm!(gemm_256x128_lnrope, 4, 4, 8, 2, 3, EPI_LN | EPI_ROPE);
    gemm!(gemm_256x128_lngeglu, 4, 4, 8, 2, 3, EPI_LN | EPI_GEGLU);
    gemm!(gemm_256x128_resstats, 4, 4, 8, 2, 3, EPI_RES | EPI_STATS);
    gemm!(gemm_256x128_lnbias, 4, 4, 8, 2, 3, EPI_LN | EPI_BIAS);
    gemm!(gemm_256x128_lnbiasrelu, 4, 4, 8, 2, 3, EPI_LN | EPI_BIAS | EPI_RELU);
    gemm!(gemm_256x128_lnbiasgelu, 4, 4, 8, 2, 3, EPI_LN | EPI_BIAS | EPI_GELU);
    gemm!(gemm_256x128_biasresstats, 4, 4, 8, 2, 3, EPI_BIAS | EPI_RES | EPI_STATS);
}

// needed for binary crate; never ran.
fn main() {}
