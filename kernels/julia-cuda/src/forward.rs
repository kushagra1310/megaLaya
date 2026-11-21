//! The forward pass on the GPU, as separate launches: the encoder layers (`GpuEncoder`) and the
//! head (`GpuHead`), each with the buffers it runs on.

use std::sync::Arc;

use color_eyre::eyre::ensure;
use cudarc::driver::{CudaSlice, CudaStream, CudaView, LaunchConfig, PushKernelArg};
use half::f16;

use crate::{
    D,
    gemm::{self, Config, Epilogue, Gemm, LnInputs},
    weights::GpuWeights,
};

/// GLiDE's head in place of Julia's: the readout (one row per request) has the same interface.
#[cfg(feature = "glide")]
pub use crate::readout::{GpuHead, HeadBuffers};

/// The most option markers a request has (julia-rs's `sequence` allows 2 to 20 options).
pub const MAX_MARKERS: usize = 20;

/// The most requests concatenated into one batch (`engine::launch_batch`), and so the most marker
/// rows a set of head buffers has room for.
pub const MAX_BATCH: usize = 32;
pub const MAX_BATCH_MARKERS: usize = MAX_MARKERS * MAX_BATCH;

/// The key bounds of a batch of requests of `lengths` rows concatenated in that order: for each
/// row, the first row of its request and one past its last (`attention_seg`'s `bounds`).
pub fn batch_bounds(lengths: &[usize]) -> Vec<u32> {
    let mut b = Vec::with_capacity(2 * lengths.iter().sum::<usize>());
    let mut start = 0;
    for &n in lengths {
        for _ in 0..n {
            b.extend([start as u32, (start + n) as u32]);
        }
        start += n;
    }
    b
}

/// The encoder's device buffers, sized for up to `max_n` rows: what `GpuEncoder` runs on, kept
/// between requests (`GpuEncoder::from_buffers` / `into_buffers`) so a request allocates nothing.
///
/// Nothing in them has to be zero when a request starts, whatever earlier requests left:
/// - `x`, `qkv`, `o`, `m`: every row below the request's n is written (by `embed`, the qkv GEMM,
///   attention, wi) before it is read, and rows past n are never read as data: the GEMMs and
///   attention test `r < m` / `r < n` against their m / n arguments, not the buffer's size.
/// - `stats_attn`, `stats_mlp`: accumulated into (atomically) by wo / wo_mlp, so they must be zero
///   before those, and always are: the qkv GEMM (the layer kernel's first phase) clears all
///   `2n` values of `stats_attn` before wo of the same layer adds into it, and wi (the layer
///   kernel's wo phase) clears `stats_mlp` before wo_mlp. The qkv GEMM of layer 0 is the one
///   reader of `stats_mlp` that no wo_mlp has written yet, and it has no LayerNorm (no ln
///   inputs), so it doesn't read it.
/// - `bounds`, `rope_global`, `rope_local`: a batch's key bounds and RoPE tables, written by
///   `GpuEncoder::set_batch` before a batch runs, unused by a single request.
/// - `bar`: the layer kernel's running arrival count, never reset (the kernels compare
///   wrapping), so it keeps running across requests: `bar_count` travels with the buffer and is
///   what the host's next `bar_base` is. Every launched barrier completes, so after each launch
///   the counter equals `bar_count`. Buffers of a request that failed part-way are dropped, not
///   reused, so a count the host and device disagree on is never kept.
pub struct EncoderBuffers {
    pub x: CudaSlice<f16>,
    pub qkv: CudaSlice<f16>,
    pub o: CudaSlice<f16>,
    pub m: CudaSlice<f16>,
    pub stats_attn: CudaSlice<f32>,
    pub stats_mlp: CudaSlice<f32>,
    pub bounds: CudaSlice<u32>,
    pub rope_global: CudaSlice<f32>,
    pub rope_local: CudaSlice<f32>,
    pub bar: CudaSlice<u32>,
    pub bar_count: u32,
}

impl EncoderBuffers {
    pub fn new(stream: &Arc<CudaStream>, max_n: usize, inter: usize) -> color_eyre::Result<Self> {
        Ok(Self {
            x: stream.alloc_zeros(max_n * D)?,
            qkv: stream.alloc_zeros(max_n * 3 * D)?,
            o: stream.alloc_zeros(max_n * D)?,
            m: stream.alloc_zeros(max_n * inter)?,
            stats_attn: stream.alloc_zeros(2 * max_n)?,
            stats_mlp: stream.alloc_zeros(2 * max_n)?,
            bounds: stream.alloc_zeros(2 * max_n)?,
            rope_global: stream.alloc_zeros(max_n * 64)?,
            rope_local: stream.alloc_zeros(max_n * 64)?,
            bar: stream.alloc_zeros(1)?,
            bar_count: 0,
        })
    }
}

/// The encoder layers on the GPU, with the forward pass's buffers: the stream `x`, and the two
/// statistics buffers in turn (wo writes `stats_attn` for wi, wo_mlp `stats_mlp` for the next
/// qkv; each is cleared by the GEMM before its writer: qkv clears `stats_attn`, wi `stats_mlp`).
///
/// The buffers may be bigger than the request (`from_buffers`): `n` rows are in use, and every
/// dimension comes from `n` and `inter`, never from a buffer's length; the kernels get views of
/// the first `n` rows.
pub struct GpuEncoder<'a> {
    pub stream: &'a Arc<CudaStream>,
    pub kernels: &'a crate::Kernels,
    pub scratch: &'a gemm::Scratch,
    pub w: &'a GpuWeights,
    pub eps: f32,
    /// The sliding-window layers' reach: keys with |i − j| <= window.
    pub window: usize,
    /// Overrides `gemm::choose` for every GEMM (for sweeps).
    pub config: Option<Config>,
    pub sms: usize,
    /// Rows (tokens) of this request, and the MLP's intermediate size.
    n: usize,
    inter: usize,
    pub x: CudaSlice<f16>,
    pub qkv: CudaSlice<f16>,
    pub o: CudaSlice<f16>,
    pub m: CudaSlice<f16>,
    pub stats_attn: CudaSlice<f32>,
    pub stats_mlp: CudaSlice<f32>,
    /// Run each layer as one persistent launch (`layer`)
    /// instead of five.
    pub fused: bool,
    /// The layer kernel's grid-barrier counter, and the arrivals counted so far.
    pub bar: CudaSlice<u32>,
    pub bar_count: u32,
    /// With `fused`: the layer kernel as five plain launches per layer, one phase each (same
    /// grid and tasks, launch boundaries in place of the grid barriers), for measurements.
    pub split_phases: bool,
    /// With `fused`: at most this many blocks (for measurements).
    pub grid_cap: Option<u32>,
    /// With `fused`: overrides `default_plan` (for sweeps).
    pub plan: Option<LayerPlan>,
    /// With `fused`: the original grid barrier, with two fences on each side (for comparison).
    pub two_fence_barrier: bool,
    /// With `fused`: the layer kernel's timestamps (`prof`), `PROF_WORDS` u64 per block of the
    /// largest grid, per layer; None: no profiling.
    pub prof: Option<CudaSlice<u64>>,
    /// Plan and size the grid for the megakernel (`model`, `launch_model`) instead of the layer
    /// kernel: its own resident blocks per SM.
    pub mega: bool,
    /// A batch of requests concatenated into the `n` rows (`set_batch`): per-row key bounds for
    /// attention (`bounds`, 2n values) and RoPE tables with each request's positions from 0
    /// (`rope_global`, `rope_local`, n positions each). The per-step kernels and the layer
    /// kernel; not the megakernel.
    pub batch: bool,
    pub bounds: CudaSlice<u32>,
    pub rope_global: CudaSlice<f32>,
    pub rope_local: CudaSlice<f32>,
    /// With `mega`: before each grid barrier, an L2 prefetch of the W rows of the block's
    /// first task in the next phase (the `model_pre` / `model_head_pre` kernels).
    pub preload: bool,
}

impl<'a> GpuEncoder<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        stream: &'a Arc<CudaStream>,
        kernels: &'a crate::Kernels,
        scratch: &'a gemm::Scratch,
        w: &'a GpuWeights,
        eps: f32,
        window: usize,
        sms: usize,
        x: CudaSlice<f16>,
        inter: usize,
    ) -> color_eyre::Result<Self> {
        let n = x.len() / D;
        let b = EncoderBuffers::new(stream, n, inter)?;
        Ok(Self::from_buffers(
            stream,
            kernels,
            scratch,
            w,
            eps,
            window,
            sms,
            n,
            inter,
            EncoderBuffers { x, ..b },
        ))
    }

    /// An encoder for `n` rows on `b`, which has room for at least `n` (the caller's check); the
    /// contents may be anything (see `EncoderBuffers`), but `x` has to be written (embed) first.
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        stream: &'a Arc<CudaStream>,
        kernels: &'a crate::Kernels,
        scratch: &'a gemm::Scratch,
        w: &'a GpuWeights,
        eps: f32,
        window: usize,
        sms: usize,
        n: usize,
        inter: usize,
        b: EncoderBuffers,
    ) -> Self {
        Self {
            stream,
            kernels,
            scratch,
            w,
            eps,
            window,
            config: None,
            sms,
            n,
            inter,
            x: b.x,
            qkv: b.qkv,
            o: b.o,
            m: b.m,
            stats_attn: b.stats_attn,
            stats_mlp: b.stats_mlp,
            batch: false,
            bounds: b.bounds,
            rope_global: b.rope_global,
            rope_local: b.rope_local,
            fused: false,
            bar: b.bar,
            bar_count: b.bar_count,
            split_phases: false,
            grid_cap: None,
            plan: None,
            two_fence_barrier: false,
            prof: None,
            mega: false,
            preload: false,
        }
    }

    /// The buffers back, with the barrier count they're at.
    pub fn into_buffers(self) -> EncoderBuffers {
        EncoderBuffers {
            x: self.x,
            qkv: self.qkv,
            o: self.o,
            m: self.m,
            stats_attn: self.stats_attn,
            stats_mlp: self.stats_mlp,
            bounds: self.bounds,
            rope_global: self.rope_global,
            rope_local: self.rope_local,
            bar: self.bar,
            bar_count: self.bar_count,
        }
    }

    /// This request's rows.
    pub fn rows(&self) -> usize {
        self.n
    }

    /// Sets the encoder up for a batch of requests of `lengths` rows concatenated in that order
    /// (they sum to its `n`): uploads each row's key bounds, and copies each request's first
    /// rows of the RoPE tables to its rows, so its positions start at 0. Queued on the stream.
    pub fn set_batch(&mut self, lengths: &[usize]) -> color_eyre::Result<()> {
        let n = self.n;
        ensure!(
            lengths.iter().sum::<usize>() == n && lengths.iter().all(|&l| l > 0),
            "batch: requests of {lengths:?} rows for a stream of {n}"
        );
        ensure!(
            self.bounds.len() >= 2 * n
                && self.rope_global.len() >= n * 64
                && self.rope_local.len() >= n * 64,
            "batch: the buffers have no room for {n} rows"
        );
        let bounds = batch_bounds(lengths);
        self.stream
            .memcpy_htod(&bounds, &mut self.bounds.slice_mut(..2 * n))?;
        let lay = &self.w.layout;
        for (table, out) in [
            (lay.rope_global, &mut self.rope_global),
            (lay.rope_local, &mut self.rope_local),
        ] {
            let mut start = 0;
            for &len in lengths {
                ensure!(
                    table.len >= len * 64,
                    "batch: the RoPE tables are too short for {len} positions"
                );
                let src = self.w.f32.slice(table.start..table.start + len * 64);
                self.stream
                    .memcpy_dtod(&src, &mut out.slice_mut(start * 64..(start + len) * 64))?;
                start += len;
            }
        }
        self.batch = true;
        Ok(())
    }

    /// The residual stream's `n` rows (`x` itself may be bigger).
    pub fn x_view(&self) -> CudaView<'_, f16> {
        self.x.slice(..self.n * D)
    }

    pub fn config_for(&self, n: usize, k: usize) -> Config {
        self.config
            .unwrap_or_else(|| gemm::choose(self.rows(), n, k, self.sms))
    }

    /// Queues layer `l`'s qkv GEMM (the stream → `qkv`).
    pub fn launch_qkv(&mut self, l: usize) -> color_eyre::Result<()> {
        let lay = &self.w.layout.layers[l];
        let w = self.w.f16.slice(lay.wqkv.range());
        let colsum = lay.qkv_colsum.map(|c| self.w.f32.slice(c.range()));
        let n = self.n;
        let rope = match (self.batch, lay.global) {
            (true, true) => self.rope_global.slice(..n * 64),
            (true, false) => self.rope_local.slice(..n * 64),
            (false, true) => self.w.f32.slice(self.w.layout.rope_global.range()),
            (false, false) => self.w.f32.slice(self.w.layout.rope_local.range()),
        };
        let cfg = self.config_for(3 * D, D);
        let (x, stats_mlp) = (self.x.slice(..n * D), self.stats_mlp.slice(..2 * n));
        let (mut qkv, mut zero) = (
            self.qkv.slice_mut(..n * 3 * D),
            self.stats_attn.slice_mut(..2 * n),
        );
        let g = Gemm {
            epi: if colsum.is_some() {
                Epilogue::LnRope
            } else {
                Epilogue::Rope
            },
            rope: Some(&rope),
            bias: None,
            a: &x,
            w: &w,
            k: D,
            c: &mut qkv,
            ln: colsum.as_ref().map(|colsum| LnInputs {
                stats: &stats_mlp,
                colsum,
                eps: self.eps,
            }),
            stats_out: None,
            zero: Some(&mut zero),
        };
        gemm::launch(self.stream, &self.kernels.gemm, self.scratch, cfg, g)
    }

    /// Queues layer `l`'s attention (qkv → o).
    pub fn launch_attention(&mut self, l: usize) -> color_eyre::Result<()> {
        let window = if self.w.layout.layers[l].global {
            0
        } else {
            self.window
        };
        let n = self.n;
        if self.batch {
            return crate::attn::launch_seg(
                self.stream,
                &self.kernels.attention_seg,
                &self.qkv.slice(..n * 3 * D),
                &mut self.o.slice_mut(..n * D),
                window,
                &self.bounds.slice(..2 * n),
            );
        }
        crate::attn::launch(
            self.stream,
            &self.kernels.attention,
            &self.qkv.slice(..n * 3 * D),
            &mut self.o.slice_mut(..n * D),
            window,
        )
    }

    /// Queues all of layer `l`: qkv, attention, wo, wi, wo_mlp; as one launch if `fused`.
    pub fn launch_layer(&mut self, l: usize) -> color_eyre::Result<()> {
        if self.fused {
            return self.launch_layer_fused(l);
        }
        self.launch_qkv(l)?;
        self.launch_attention(l)?;
        self.launch_wo(l)?;
        self.launch_wi(l)?;
        self.launch_wo_mlp(l)
    }

    /// The layer kernel's plan for this token count and GPU: for each GEMM, the tile and
    /// split-K with the lowest `phase_cost` (GLiDE's builds: `gemm_plan_glide`); for global attention, key ranges while the tasks
    /// still fit on the GPU at once, at least two key blocks each (on the 2080 Ti at 363 tokens,
    /// 3 ranges: 15.4 instead of 20.8 µs per global layer; at 72-607 tokens:
    /// the best count or within 0.4 µs per layer of it). Sliding-window layers keep whole key
    /// ranges: a tile reaches only 3 key blocks, and splitting them was never faster.
    pub fn default_plan(&self) -> LayerPlan {
        let (n, inter) = (self.n, self.inter);
        let (sms, per_sm) = (self.sms, self.per_sm());
        let mut plan = LayerPlan {
            bm: [32; 4],
            bn: [64; 4],
            splits: [1; 4],
            kv: [1; 2],
        };
        let shapes = [(3 * D, D), (D, D), (2 * inter, D), (D, inter)];
        for (g, &(cols, k)) in shapes.iter().enumerate() {
            ((plan.bm[g], plan.bn[g]), plan.splits[g]) = match cfg!(feature = "glide") {
                true => gemm_plan_glide(n, cols, k, sms, g == 0),
                false => gemm_plan(n, cols, k, sms, per_sm),
            };
        }
        let (blocks, tiles) = (n.div_ceil(64), n.div_ceil(64) * (D / 64));
        plan.kv[0] = (sms * per_sm / tiles).min(blocks.div_ceil(2)).clamp(1, 6) as u32;
        plan
    }

    pub fn plan(&self) -> LayerPlan {
        self.plan.unwrap_or_else(|| self.default_plan())
    }

    /// The tasks of each of the layer kernel's phases under `plan`, in a global (or
    /// sliding-window) layer.
    pub fn layer_tasks(&self, plan: LayerPlan, global: bool) -> [usize; 5] {
        let (n, inter) = (self.n, self.inter);
        let gemm = |g: usize, cols: usize| {
            (cols / plan.bn[g]) * n.div_ceil(plan.bm[g]) * plan.splits[g] as usize
        };
        let kv = plan.kv[if global { 0 } else { 1 }] as usize;
        [
            gemm(0, 3 * D),
            n.div_ceil(64) * (D / 64) * kv,
            gemm(1, D),
            gemm(2, 2 * inter),
            gemm(3, D),
        ]
    }

    /// The layer kernel's grid for layer `l`: as many blocks as fit on the GPU at once, but no
    /// more than the largest phase has tasks (and `grid_cap`).
    pub fn layer_grid(&self, l: usize) -> u32 {
        let tasks = self.layer_tasks(self.plan(), self.w.layout.layers[l].global);
        let grid = self.max_grid().min(tasks.into_iter().max().unwrap()) as u32;
        self.grid_cap.map_or(grid, |c| grid.min(c))
    }

    /// Blocks of the layer kernel (of the megakernel, with `mega`) that fit on an SM at once.
    pub fn per_sm(&self) -> usize {
        match self.mega {
            false => self.kernels.layer.1,
            true if self.preload => self.kernels.model_pre.1,
            true => self.kernels.model.1,
        }
    }

    /// The most blocks the layer kernel (the megakernel, with `mega`) can have.
    pub fn max_grid(&self) -> usize {
        self.sms * self.per_sm()
    }

    /// Whether the kernels have `plan`'s tile heights, splits and key ranges, and the split-K /
    /// key-range scratch is big enough for it in a global (or sliding-window) layer.
    fn check_plan(&self, plan: LayerPlan, global: bool) -> color_eyre::Result<()> {
        let (n, inter) = (self.n, self.inter);
        let sc = self.scratch;
        let kv = plan.kv[if global { 0 } else { 1 }];
        ensure!(
            (0..4).all(|g| TILES.contains(&(plan.bm[g], plan.bn[g])))
                && plan.splits.iter().all(|&z| (1..=4).contains(&z))
                && (1..=6).contains(&kv),
            "layer: no such plan: {plan}"
        );
        // Split-K partials (BM × BN floats per tile and split) and key-range partials
        // (attn::PART floats per thread per tile and chunk), one counter per tile.
        let cols = [3 * D, D, 2 * inter, D];
        for g in 0..4 {
            let tiles = (cols[g] / plan.bn[g]) * n.div_ceil(plan.bm[g]);
            ensure!(
                cols[g] % plan.bn[g] == 0
                    && tiles * plan.splits[g] as usize * plan.bm[g] * plan.bn[g] <= sc.ws.len()
                    && tiles <= sc.counters.len(),
                "layer: the split-K scratch is too small for {n} tokens ({plan})"
            );
        }
        let attn_tiles = n.div_ceil(64) * (D / 64);
        ensure!(
            attn_tiles * kv as usize * crate::attn::PART * 128 <= sc.ws.len()
                && attn_tiles <= sc.counters.len(),
            "layer: the key-range scratch is too small for {n} tokens ({plan})"
        );
        Ok(())
    }

    /// The megakernel's grid for the embedding and the first `n_layers` layers: as many blocks
    /// as fit on the GPU at once, but no more than the largest phase of any of those layers has
    /// tasks (the embedding alone: a block per 4 tokens), and `grid_cap`. One grid for the whole
    /// launch, where the layer kernel's is per layer.
    pub fn model_grid(&self, n_layers: usize) -> u32 {
        let plan = self.plan();
        let tasks = (self.w.layout.layers[..n_layers].iter())
            .flat_map(|lay| self.layer_tasks(plan, lay.global))
            .max()
            .unwrap_or(self.rows().div_ceil(4));
        let grid = self.max_grid().min(tasks) as u32;
        self.grid_cap.map_or(grid, |c| grid.min(c))
    }

    /// Queues the embedding of `ids` (into the stream) and the first `n_layers` encoder layers
    /// as one cooperative launch of the megakernel (`model`): the layer kernel's phases for
    /// every layer, under the same plan, with a grid barrier where it has a launch boundary.
    /// For `mega` (the plan and the grid are then the megakernel's).
    pub fn launch_model(
        &mut self,
        ids: &CudaSlice<u32>,
        n_layers: usize,
    ) -> color_eyre::Result<()> {
        self.launch_model_with(ids, n_layers, None)
    }

    /// `launch_model` for every layer, and then the head (`head`, on this encoder's rows, with
    /// question type `qtype`) in the same launch: one launch from the token ids to the logits
    /// (in `head.logits`). The head's phases are `GpuHead`'s launches with the same tile plans:
    /// `GpuHead::config` / `config_markers` per GEMM (the 128-row shapes as 64-row tiles with
    /// the same splits, which is the same arithmetic per row), its last layer on the marker rows,
    /// so the logits are the launch-based head's up to the order of the row statistics' atomic
    /// adds. Needs `head.markers_only()`.
    pub fn launch_model_head(
        &mut self,
        ids: &CudaSlice<u32>,
        head: &GpuHead,
        qtype: usize,
    ) -> color_eyre::Result<()> {
        self.launch_model_with(ids, self.w.layout.layers.len(), Some((head, qtype)))
    }

    fn launch_model_with(
        &mut self,
        ids: &CudaSlice<u32>,
        n_layers: usize,
        head: Option<(&GpuHead, usize)>,
    ) -> color_eyre::Result<()> {
        let (n, inter) = (self.n, self.inter);
        let lay = &self.w.layout;
        ensure!(self.mega, "model: the encoder isn't set up for it (`mega`)");
        ensure!(
            !(self.batch && head.is_some()),
            "model: the head inside the megakernel doesn't run batches of concatenated requests"
        );
        ensure!(
            ids.len() >= n && n > 0,
            "model: {} token ids for a stream of {n} rows",
            ids.len()
        );
        ensure!(
            n_layers <= lay.layers.len()
                && self.w.layer_table.len() == lay.layers.len() * crate::weights::LAYER_WORDS,
            "model: {n_layers} layers of {}",
            lay.layers.len()
        );
        let plan = self.plan();
        for global in [true, false] {
            if lay.layers[..n_layers].iter().any(|l| l.global == global) {
                self.check_plan(plan, global)?;
            }
        }
        // A batch's positions start again at each request (its own tables, `set_batch`).
        ensure!(
            self.batch || (lay.rope_global.len >= n * 64 && lay.rope_local.len >= n * 64),
            "model: the RoPE tables are too short for {n} positions"
        );
        ensure!(
            lay.tok_embeddings.len.is_multiple_of(D) && lay.emb_norm.len == D,
            "model: the embedding table isn't [vocab, {D}]"
        );
        let ha = match head {
            None => ModelHead::default(),
            #[cfg(not(feature = "glide"))]
            Some((h, qtype)) => {
                ensure!(
                    n_layers == lay.layers.len(),
                    "model: the head after some layers only"
                );
                h.model_args(qtype, n)?
            }
            #[cfg(feature = "glide")]
            Some(_) => color_eyre::eyre::bail!("GLiDE's readout doesn't run in the megakernel"),
        };
        // The encoder's grid, or more if the head has a phase with more tasks; no more than
        // fit at once (`model_head` has its own registers). The `_pre` kernels with `preload`.
        let k = &self.kernels;
        let (f, per_sm) = match (head, self.preload, self.batch) {
            (None, false, false) => &k.model,
            (Some(_), false, _) => &k.model_head,
            (None, true, false) => &k.model_pre,
            (Some(_), true, _) => &k.model_head_pre,
            (None, false, true) => &k.model_batch,
            (None, true, true) => &k.model_batch_pre,
        };
        let fit = self.sms * per_sm;
        let grid = (self.model_grid(n_layers) as usize).max(ha.tasks).min(fit) as u32;
        let grid = self.grid_cap.map_or(grid, |c| grid.min(c));
        let (s, sc) = (self.stream, self.scratch);
        let args: [u64; 13] = [
            gemm::ptr(s, ids),
            gemm::ptr(s, &self.w.f16.slice(lay.tok_embeddings.range())),
            gemm::ptr(s, &self.w.f32.slice(lay.emb_norm.range())),
            gemm::ptr(s, &self.x),
            gemm::ptr(s, &self.qkv),
            gemm::ptr(s, &self.o),
            gemm::ptr(s, &self.m),
            gemm::ptr(s, &self.stats_attn),
            gemm::ptr(s, &self.stats_mlp),
            gemm::ptr(s, &sc.ws),
            gemm::ptr(s, &sc.counters),
            gemm::ptr(s, &self.bar),
            gemm::ptr(s, &self.w.layer_table),
        ];
        // A batch (`model_batch`): its own RoPE tables (n positions, checked by `set_batch`) and
        // key bounds.
        let batch: [u64; 3] = [
            gemm::ptr(s, &self.rope_global),
            gemm::ptr(s, &self.rope_local),
            gemm::ptr(s, &self.bounds),
        ];
        let (n32, inter32, layers32) = (n as u32, inter as u32, n_layers as u32);
        let window = self.window as u32;
        let mis = pack_nibbles(&plan.codes());
        let splits = pack_nibbles(&plan.splits);
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: crate::persistent_smem_bytes(),
        };
        let base = self.bar_count;
        let mut launch = s.launch_builder(f);
        // model(tokens, table, gamma, x, qkv, o, mbuf, stats_attn, stats_mlp, ws, counters, bar,
        // bar_base, layers, n_layers, m, inter, eps, window, mis, splits, kv_global, kv_local);
        // model_batch: the same, then brope_global, brope_local, bounds;
        // model_head: the same as model, then head, hbuf, n_head, qtype, n_markers, ff, hmis,
        // hsplits.
        // The `_pre` kernels take the same arguments as their plain twins.
        for a in &args[..12] {
            launch.arg(a);
        }
        launch
            .arg(&base)
            .arg(&args[12])
            .arg(&layers32)
            .arg(&n32)
            .arg(&inter32)
            .arg(&self.eps)
            .arg(&window)
            .arg(&mis)
            .arg(&splits)
            .arg(&plan.kv[0])
            .arg(&plan.kv[1]);
        if head.is_some() {
            launch
                .arg(&ha.head)
                .arg(&ha.hbuf)
                .arg(&ha.n_head)
                .arg(&ha.qtype)
                .arg(&ha.k)
                .arg(&ha.ff)
                .arg(&ha.mis)
                .arg(&ha.splits);
        } else if self.batch {
            launch.arg(&batch[0]).arg(&batch[1]).arg(&batch[2]);
        }
        // SAFETY: the token ids are the tokenizer's (rows of the [vocab, D] table, whose span and
        // the D-long emb_norm are 128-byte aligned); the buffers are the encoder's ([n, D] x and
        // o, [n, 3D] qkv, [n, inter] m, 2n statistics each), all cudarc allocations; the layer
        // table has LAYER_WORDS per layer for n_layers layers (checked), each pointing at that
        // layer's weight spans (`GpuWeights::upload`), and its RoPE table covers n positions
        // (checked), or, in a batch, the encoder's own tables and bounds do (`set_batch`'s checks;
        // never with the head); the split-K / key-range scratch is big enough for the plan in both kinds of
        // layer (checked; tile heights 32 or 64, 1-4 splits, 1-6 key ranges). The head, if any:
        // `GpuHead::model_args`' checks (its tables, buffers for n rows and k markers, rows < n,
        // the type embedding, its plans and their scratch); null otherwise. A cooperative
        // launch with at most the resident number of blocks of this kernel, so its barriers
        // can't deadlock. 128 threads, as the kernel assumes.
        let name = match (head.is_some(), self.preload, self.batch) {
            (false, false, false) => "model",
            (true, false, _) => "model_head",
            (false, true, false) => "model_pre",
            (true, true, _) => "model_head_pre",
            (false, false, true) => "model_batch",
            (false, true, true) => "model_batch_pre",
        };
        crate::flame::around(
            self.stream,
            || name.into(),
            || unsafe { launch.launch_cooperative(cfg) },
        )?;
        // One barrier before each layer (after the embedding or the layer before) and four
        // inside it; the head's.
        let barriers = 5 * layers32 + ha.barriers;
        self.bar_count = self.bar_count.wrapping_add(barriers * grid);
        Ok(())
    }

    /// Queues layer `l` as one cooperative launch of the persistent layer kernel.
    pub fn launch_layer_fused(&mut self, l: usize) -> color_eyre::Result<()> {
        let (n, inter) = (self.n, self.inter);
        let (f, plan, grid) = (&self.kernels.layer.0, self.plan(), self.layer_grid(l));
        let sc = self.scratch;
        let lay = &self.w.layout.layers[l];
        let kv = plan.kv[if lay.global { 0 } else { 1 }];
        self.check_plan(plan, lay.global)?;
        let s = self.stream;
        let rope = match lay.global {
            true => self.w.layout.rope_global,
            false => self.w.layout.rope_local,
        };
        // A batch's positions start again at each request (its own tables, `set_batch`).
        ensure!(
            self.batch || rope.len >= n * 64,
            "layer: the RoPE table is too short for {n} positions"
        );
        let (f16s, f32s) = (&self.w.f16, &self.w.f32);
        let wptr = |r: std::ops::Range<usize>| gemm::ptr(s, &f16s.slice(r));
        let vptr = |r: std::ops::Range<usize>| gemm::ptr(s, &f32s.slice(r));
        // A batch: its own RoPE tables (n positions, checked by `set_batch`) and key bounds.
        let (rope_ptr, bounds) = match (self.batch, lay.global) {
            (false, _) => (vptr(rope.range()), 0),
            (true, true) => (gemm::ptr(s, &self.rope_global), gemm::ptr(s, &self.bounds)),
            (true, false) => (gemm::ptr(s, &self.rope_local), gemm::ptr(s, &self.bounds)),
        };
        let args: [u64; 16] = [
            gemm::ptr(s, &self.x),
            gemm::ptr(s, &self.qkv),
            gemm::ptr(s, &self.o),
            gemm::ptr(s, &self.m),
            gemm::ptr(s, &self.stats_attn),
            gemm::ptr(s, &self.stats_mlp),
            gemm::ptr(s, &sc.ws),
            gemm::ptr(s, &sc.counters),
            gemm::ptr(s, &self.bar),
            wptr(lay.wqkv.range()),
            lay.qkv_colsum.map_or(0, |c| vptr(c.range())),
            rope_ptr,
            wptr(lay.wo.range()),
            wptr(lay.wi.range()),
            vptr(lay.wi_colsum.range()),
            wptr(lay.wo_mlp.range()),
        ];
        let window = if lay.global { 0 } else { self.window as u32 };
        let (n32, inter32) = (n as u32, inter as u32);
        let prof = match &self.prof {
            Some(p) => {
                let words = crate::profile::PROF_WORDS * self.max_grid();
                ensure!(
                    p.len() >= (l + 1) * words,
                    "layer: the profile buffer is too small"
                );
                gemm::ptr(s, p) + (l * words * 8) as u64
            }
            None => 0,
        };
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: crate::persistent_smem_bytes(),
        };
        let pack = |v: [u32; 4]| v.iter().rev().fold(0, |a, &x| (a << 4) | x);
        let mis = pack(plan.codes());
        let splits = pack(plan.splits);
        let old_barrier = if self.two_fence_barrier { 1 << 8 } else { 0 };
        // All five phases with grid barriers, or each on its own (no barriers).
        let launches: &[u32] = match self.split_phases {
            false => &[0x1f],
            true => &[1, 2, 4, 8, 16],
        };
        for &phases in launches {
            let phases = phases | old_barrier;
            let base = self.bar_count;
            let mut launch = s.launch_builder(f);
            // layer(x, qkv, o, mbuf, stats_attn, stats_mlp, ws, counters, bar, bar_base, wqkv,
            // qkv_colsum, rope, wo, wi, wi_colsum, wo_mlp, m, inter, eps, window, mis, splits,
            // kv_chunks, phases, prof, bounds)
            for a in &args[..9] {
                launch.arg(a);
            }
            launch.arg(&base);
            for a in &args[9..] {
                launch.arg(a);
            }
            launch
                .arg(&n32)
                .arg(&inter32)
                .arg(&self.eps)
                .arg(&window)
                .arg(&mis)
                .arg(&splits)
                .arg(&kv)
                .arg(&phases)
                .arg(&prof)
                .arg(&bounds);
            // SAFETY: the buffers are the encoder's (at least [n, D] x and o, [n, 3D] qkv,
            // [n, inter] m, 2n statistics each; they may be bigger, the kernel is given n) and the weights' spans for layer l, all 16-byte aligned; the
            // split-K / key-range scratch and the RoPE table are big enough for the plan (checked;
            // tile heights 32 or 64, 1-4 splits, 1-6 key ranges); qkv_colsum is null
            // only in layer 0, which has no LayerNorm; prof is null or has PROF_WORDS per block
            // for this layer (checked, grid <= max_grid); bounds is null, or with `batch` a pair
            // per row (`set_batch`). With barriers (more than one phase), a
            // cooperative launch with at most the resident number of blocks, so they can't
            // deadlock; one phase has none. 128 threads, as the kernel assumes.
            crate::flame::around(
                self.stream,
                || "layer".into(),
                || unsafe {
                    match (phases & 0x1f).count_ones() {
                        1 => launch.launch(cfg),
                        _ => launch.launch_cooperative(cfg),
                    }
                },
            )?;
            let barriers = (phases & 0x1f).count_ones() - 1;
            self.bar_count = self.bar_count.wrapping_add(barriers * grid);
        }
        Ok(())
    }

    /// Queues layer `l`'s Wo GEMM (stream += o · Woᵀ).
    pub fn launch_wo(&mut self, l: usize) -> color_eyre::Result<()> {
        let w = self.w.f16.slice(self.w.layout.layers[l].wo.range());
        let cfg = self.config_for(D, D);
        let n = self.n;
        let o = self.o.slice(..n * D);
        let (mut x, mut stats) = (
            self.x.slice_mut(..n * D),
            self.stats_attn.slice_mut(..2 * n),
        );
        let g = Gemm {
            epi: Epilogue::ResStats,
            a: &o,
            w: &w,
            k: D,
            c: &mut x,
            ln: None,
            stats_out: Some(&mut stats),
            zero: None,
            rope: None,
            bias: None,
        };
        gemm::launch(self.stream, &self.kernels.gemm, self.scratch, cfg, g)
    }

    /// Queues layer `l`'s Wi GEMM (m = GeGLU(LN(stream) · Wiᵀ)).
    pub fn launch_wi(&mut self, l: usize) -> color_eyre::Result<()> {
        let lay = &self.w.layout.layers[l];
        let w = self.w.f16.slice(lay.wi.range());
        let colsum = self.w.f32.slice(lay.wi_colsum.range());
        let (n, inter) = (self.n, self.inter);
        let cfg = self.config_for(2 * inter, D);
        let (x, stats_attn) = (self.x.slice(..n * D), self.stats_attn.slice(..2 * n));
        let (mut m, mut zero) = (
            self.m.slice_mut(..n * inter),
            self.stats_mlp.slice_mut(..2 * n),
        );
        let g = Gemm {
            epi: Epilogue::LnGeglu,
            a: &x,
            w: &w,
            k: D,
            c: &mut m,
            ln: Some(LnInputs {
                stats: &stats_attn,
                colsum: &colsum,
                eps: self.eps,
            }),
            stats_out: None,
            zero: Some(&mut zero),
            rope: None,
            bias: None,
        };
        gemm::launch(self.stream, &self.kernels.gemm, self.scratch, cfg, g)
    }

    /// Queues layer `l`'s Wo_mlp GEMM (stream += m · Wo_mlpᵀ).
    pub fn launch_wo_mlp(&mut self, l: usize) -> color_eyre::Result<()> {
        let w = self.w.f16.slice(self.w.layout.layers[l].wo_mlp.range());
        let (n, inter) = (self.n, self.inter);
        let cfg = self.config_for(D, inter);
        let m = self.m.slice(..n * inter);
        let (mut x, mut stats) = (self.x.slice_mut(..n * D), self.stats_mlp.slice_mut(..2 * n));
        let g = Gemm {
            epi: Epilogue::ResStats,
            a: &m,
            w: &w,
            k: inter,
            c: &mut x,
            ln: None,
            stats_out: Some(&mut stats),
            zero: None,
            rope: None,
            bias: None,
        };
        gemm::launch(self.stream, &self.kernels.gemm, self.scratch, cfg, g)
    }
}

#[cfg(not(feature = "glide"))]
/// `nn.LayerNorm`'s default eps: Julia's head and scorer LayerNorms don't set one (julia-rs's
/// `TORCH_LN_EPS`).
pub const HEAD_LN_EPS: f32 = 1e-5;

#[cfg(not(feature = "glide"))]
/// The head's device buffers, sized for up to `max_n` rows and `MAX_MARKERS` markers, kept between
/// requests like `EncoderBuffers`. Nothing has to be zero at the start of a request:
/// - `x`, `qkv`, `o`, `f`, `y`: rows below n are written (norm_add, then the GEMMs and
///   attention) before they're read; rows past n are never read as data (as in the encoder).
/// - `stats_a`: written (not added) for all `2n` values by norm_add before in_proj reads it;
///   later linear1 clears it before linear2 accumulates into it.
/// - `stats_b`: in_proj clears it before out_proj accumulates into it, and nothing reads it
///   before linear1.
/// - `markers`: uploaded per request (`k` values); `logits`: `score` writes all `k` values.
/// - The compact marker rows (`*_m`, `max_markers` rows each): `x_m` and `qkv_m` are written by
///   `gather_rows` before they're read, `o_m`, `f_m`, `y_m` by their kernels; `stats_b_m` is
///   cleared by in_proj and `stats_a_m` by linear1 before anything accumulates into them; `iota`
///   (0, 1, … `max_markers` − 1) is uploaded once.
/// - `bounds`, `marker_bounds`: a batch's key bounds per row and per marker row, uploaded by
///   `GpuHead::set_batch` before a batch runs, unused by a single request.
/// - `table`: the addresses of the buffers above for the megakernel's head (`HEAD_BUF_WORDS`),
///   uploaded once.
pub struct HeadBuffers {
    pub x: CudaSlice<f16>,
    pub qkv: CudaSlice<f16>,
    pub o: CudaSlice<f16>,
    pub f: CudaSlice<f16>,
    pub y: CudaSlice<f16>,
    pub stats_a: CudaSlice<f32>,
    pub stats_b: CudaSlice<f32>,
    pub markers: CudaSlice<u32>,
    pub logits: CudaSlice<f32>,
    pub x_m: CudaSlice<f16>,
    pub qkv_m: CudaSlice<f16>,
    pub o_m: CudaSlice<f16>,
    pub f_m: CudaSlice<f16>,
    pub y_m: CudaSlice<f16>,
    pub stats_a_m: CudaSlice<f32>,
    pub stats_b_m: CudaSlice<f32>,
    pub iota: CudaSlice<u32>,
    pub bounds: CudaSlice<u32>,
    pub marker_bounds: CudaSlice<u32>,
    pub table: CudaSlice<u64>,
}

#[cfg(not(feature = "glide"))]
/// u64 words in `HeadBuffers::table` (the order of the megakernel's `hbuf`): x, qkv, o, f,
/// stats_a, stats_b, markers, logits, x_m, qkv_m, o_m, f_m, y_m, stats_a_m, stats_b_m.
pub const HEAD_BUF_WORDS: usize = 15;

#[cfg(not(feature = "glide"))]
impl HeadBuffers {
    /// `ff` is the head's linear1 width (`GpuHead::ff`).
    pub fn new(
        stream: &Arc<CudaStream>,
        max_n: usize,
        ff: usize,
        max_markers: usize,
    ) -> color_eyre::Result<Self> {
        // At least one row, so no allocation is empty (without markers the head runs full).
        let km = max_markers.max(1);
        let iota: Vec<u32> = (0..km as u32).collect();
        let mut b = Self {
            x_m: stream.alloc_zeros(km * D)?,
            qkv_m: stream.alloc_zeros(km * 3 * D)?,
            o_m: stream.alloc_zeros(km * D)?,
            f_m: stream.alloc_zeros(km * ff)?,
            y_m: stream.alloc_zeros(km * D)?,
            stats_a_m: stream.alloc_zeros(2 * km)?,
            stats_b_m: stream.alloc_zeros(2 * km)?,
            iota: stream.clone_htod(&iota)?,
            bounds: stream.alloc_zeros(2 * max_n)?,
            marker_bounds: stream.alloc_zeros(2 * km)?,
            x: stream.alloc_zeros(max_n * D)?,
            qkv: stream.alloc_zeros(max_n * 3 * D)?,
            o: stream.alloc_zeros(max_n * D)?,
            f: stream.alloc_zeros(max_n * ff)?,
            y: stream.alloc_zeros(max_n * D)?,
            stats_a: stream.alloc_zeros(2 * max_n)?,
            stats_b: stream.alloc_zeros(2 * max_n)?,
            markers: stream.alloc_zeros(max_markers)?,
            logits: stream.alloc_zeros(max_markers)?,
            table: stream.alloc_zeros(HEAD_BUF_WORDS)?,
        };
        let words: [u64; HEAD_BUF_WORDS] = [
            gemm::ptr(stream, &b.x),
            gemm::ptr(stream, &b.qkv),
            gemm::ptr(stream, &b.o),
            gemm::ptr(stream, &b.f),
            gemm::ptr(stream, &b.stats_a),
            gemm::ptr(stream, &b.stats_b),
            gemm::ptr(stream, &b.markers),
            gemm::ptr(stream, &b.logits),
            gemm::ptr(stream, &b.x_m),
            gemm::ptr(stream, &b.qkv_m),
            gemm::ptr(stream, &b.o_m),
            gemm::ptr(stream, &b.f_m),
            gemm::ptr(stream, &b.y_m),
            gemm::ptr(stream, &b.stats_a_m),
            gemm::ptr(stream, &b.stats_b_m),
        ];
        stream.memcpy_htod(&words, &mut b.table)?;
        Ok(b)
    }
}

#[cfg(not(feature = "glide"))]
/// The head on the GPU: the encoder's final norm and the question type's embedding (`norm_add`),
/// the head layers (pre-LayerNorm transformer layers: in_proj, attention, out_proj, linear1,
/// ReLU, linear2), then the scorer (LayerNorm, lin1, GELU, then lin2: `score`).
///
/// Only the marker rows feed the logits, and rows interact only through attention's keys and
/// values; so, as julia-rs, the last head layer runs on the marker rows only (unless `full`):
/// its in_proj on every row (keys and values), then `gather_rows` copies the marker rows of qkv
/// and of the stream into the compact `[K, ·]` buffers (`*_m`), and attention (`attention_rows`:
/// those queries, every key), out_proj, linear1, linear2 and the scorer run on K rows. Each
/// marker row goes through the same arithmetic as in the full head: the compact GEMMs keep the
/// full head's split-K (the tile height doesn't change a row's sums), so a row's values differ
/// only by the order of the row statistics' atomic adds, which no run fixes.
///
/// The row statistics alternate between two buffers as in the encoder: `stats_a` feeds in_proj
/// (written by norm_add, then by linear2) and the scorer, `stats_b` feeds linear1 (written by
/// out_proj); in_proj clears `stats_b`, linear1 `stats_a`. In the compact layer, in_proj clears
/// `stats_b_m` instead, and `stats_b_m` / `stats_a_m` play their parts.
///
/// As `GpuEncoder`, its buffers may be bigger than the request: `n` rows and `k` markers are in
/// use, every dimension comes from `n`, `ff` and `k`, and the kernels get views.
pub struct GpuHead<'a> {
    pub stream: &'a Arc<CudaStream>,
    pub kernels: &'a crate::Kernels,
    pub scratch: &'a gemm::Scratch,
    pub w: &'a GpuWeights,
    /// The encoder's final norm eps.
    pub eps: f32,
    pub sms: usize,
    /// Rows (tokens) of this request, linear1's width, and the number of markers.
    n: usize,
    ff: usize,
    k: usize,
    /// The head's residual stream, `[n, D]`.
    pub x: CudaSlice<f16>,
    pub qkv: CudaSlice<f16>,
    pub o: CudaSlice<f16>,
    /// linear1's output, `[n, head_ff]`.
    pub f: CudaSlice<f16>,
    /// The scorer's hidden layer, `[n, D]`.
    pub y: CudaSlice<f16>,
    pub stats_a: CudaSlice<f32>,
    pub stats_b: CudaSlice<f32>,
    pub markers: CudaSlice<u32>,
    pub logits: CudaSlice<f32>,
    /// Every head layer and the scorer on all rows (the original head, for comparison).
    pub full: bool,
    /// The compact rows: the marker rows of the stream, then the last layer's and the scorer's
    /// (`[K, D]`); the gathered qkv rows (`[K, 3·D]`, attention reads their q third); attention's
    /// output; linear1's; the scorer's hidden layer; and their statistics (2K each).
    pub x_m: CudaSlice<f16>,
    pub qkv_m: CudaSlice<f16>,
    pub o_m: CudaSlice<f16>,
    pub f_m: CudaSlice<f16>,
    pub y_m: CudaSlice<f16>,
    pub stats_a_m: CudaSlice<f32>,
    pub stats_b_m: CudaSlice<f32>,
    /// 0..K, `score`'s rows in `y_m`.
    pub iota: CudaSlice<u32>,
    /// A batch of requests concatenated into the `n` rows (`set_batch`): the rows and markers
    /// of each, in order (the markers are rows of the whole stream, each request's after the one
    /// before's), and the key bounds of every row and of every marker row (attention within a
    /// request). Empty: one request.
    pub requests: Vec<(usize, usize)>,
    pub bounds: CudaSlice<u32>,
    pub marker_bounds: CudaSlice<u32>,
    /// The buffers' addresses, for the megakernel (`HeadBuffers::table`).
    pub table: CudaSlice<u64>,
}

#[cfg(not(feature = "glide"))]
impl<'a> GpuHead<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        stream: &'a Arc<CudaStream>,
        kernels: &'a crate::Kernels,
        scratch: &'a gemm::Scratch,
        w: &'a GpuWeights,
        eps: f32,
        sms: usize,
        n: usize,
        markers: &[u32],
    ) -> color_eyre::Result<Self> {
        let ff = Self::ff(w);
        let mut b = HeadBuffers::new(stream, n, ff, markers.len())?;
        stream.memcpy_htod(markers, &mut b.markers)?;
        Ok(Self::from_buffers(
            stream,
            kernels,
            scratch,
            w,
            eps,
            sms,
            n,
            markers.len(),
            b,
        ))
    }

    /// linear1's width (the head's feed-forward size).
    pub fn ff(w: &GpuWeights) -> usize {
        w.layout.head.first().map_or(0, |l| l.linear1.len / D)
    }

    /// A head for `n` rows and `k` markers on `b`, which has room for them, and whose `markers`
    /// starts with the request's `k` marker rows (the caller uploads them).
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        stream: &'a Arc<CudaStream>,
        kernels: &'a crate::Kernels,
        scratch: &'a gemm::Scratch,
        w: &'a GpuWeights,
        eps: f32,
        sms: usize,
        n: usize,
        k: usize,
        b: HeadBuffers,
    ) -> Self {
        Self {
            stream,
            kernels,
            scratch,
            w,
            eps,
            sms,
            n,
            ff: Self::ff(w),
            k,
            x: b.x,
            qkv: b.qkv,
            o: b.o,
            f: b.f,
            y: b.y,
            stats_a: b.stats_a,
            stats_b: b.stats_b,
            markers: b.markers,
            logits: b.logits,
            full: false,
            x_m: b.x_m,
            qkv_m: b.qkv_m,
            o_m: b.o_m,
            f_m: b.f_m,
            y_m: b.y_m,
            stats_a_m: b.stats_a_m,
            stats_b_m: b.stats_b_m,
            iota: b.iota,
            requests: vec![],
            bounds: b.bounds,
            marker_bounds: b.marker_bounds,
            table: b.table,
        }
    }

    /// The buffers back.
    pub fn into_buffers(self) -> HeadBuffers {
        HeadBuffers {
            x: self.x,
            qkv: self.qkv,
            o: self.o,
            f: self.f,
            y: self.y,
            stats_a: self.stats_a,
            stats_b: self.stats_b,
            markers: self.markers,
            logits: self.logits,
            x_m: self.x_m,
            qkv_m: self.qkv_m,
            o_m: self.o_m,
            f_m: self.f_m,
            y_m: self.y_m,
            stats_a_m: self.stats_a_m,
            stats_b_m: self.stats_b_m,
            iota: self.iota,
            bounds: self.bounds,
            marker_bounds: self.marker_bounds,
            table: self.table,
        }
    }

    /// Sets the head up for a batch: requests of `lengths` rows with `ks` markers each,
    /// concatenated in that order (they sum to its `n` and `k`; `markers` already holds every
    /// request's markers as rows of the whole stream, in order). Uploads the key bounds.
    pub fn set_batch(&mut self, lengths: &[usize], ks: &[usize]) -> color_eyre::Result<()> {
        let (n, k) = (self.n, self.k);
        ensure!(
            lengths.len() == ks.len()
                && lengths.iter().sum::<usize>() == n
                && ks.iter().sum::<usize>() == k
                && lengths.iter().all(|&l| l > 0),
            "head batch: requests of {lengths:?} rows and {ks:?} markers for {n} rows and {k} \
             markers"
        );
        ensure!(
            self.bounds.len() >= 2 * n && self.marker_bounds.len() >= 2 * k,
            "head batch: the buffers have no room for {n} rows and {k} markers"
        );
        let bounds = batch_bounds(lengths);
        let mut marker_bounds = Vec::with_capacity(2 * k);
        let mut start = 0;
        for (&len, &km) in lengths.iter().zip(ks) {
            for _ in 0..km {
                marker_bounds.extend([start as u32, (start + len) as u32]);
            }
            start += len;
        }
        self.stream
            .memcpy_htod(&bounds, &mut self.bounds.slice_mut(..2 * n))?;
        if k > 0 {
            self.stream
                .memcpy_htod(&marker_bounds, &mut self.marker_bounds.slice_mut(..2 * k))?;
        }
        self.requests = lengths.iter().copied().zip(ks.iter().copied()).collect();
        Ok(())
    }

    /// Whether this is a batch (`set_batch`).
    pub fn is_batch(&self) -> bool {
        !self.requests.is_empty()
    }

    fn rows(&self) -> usize {
        self.n
    }

    /// The logits (one per marker) of the request: the first `k` of `logits`.
    pub fn logits_view(&self) -> CudaView<'_, f32> {
        self.logits.slice(..self.k)
    }

    fn config(&self, n: usize, k: usize) -> Config {
        gemm::choose(self.rows(), n, k, self.sms)
    }

    /// The configuration of an `n` × `k` GEMM on the marker rows: `choose`'s tile height for K
    /// rows, but the full head's split-K, so each row's sums are the full head's (a row's
    /// accumulation order depends on the splits, not on the tile height).
    fn config_markers(&self, n: usize, k: usize) -> Config {
        Config {
            shape: gemm::choose(self.k, n, k, self.sms).shape,
            splits: self.config(n, k).splits,
        }
    }

    /// Whether the last head layer and the scorer run on the marker rows only.
    pub fn markers_only(&self) -> bool {
        !self.full && self.k > 0
    }

    /// The head's launches: norm_add, 5 per layer, the scorer's 2, and `gather_rows` with
    /// `markers_only`.
    pub fn launches(&self) -> usize {
        5 * self.w.layout.head.len() + 3 + self.markers_only() as usize
    }

    /// The megakernel's arguments for this head after the encoder (`n` rows), question type
    /// `qtype`: `GpuEncoder::launch_model_head`. The tile plans are the launches' (`config`,
    /// `config_markers`), 128-row tiles as 64-row ones with the same splits. Checks what the
    /// kernel's head phases assume, except that the markers are rows < n (the caller's check,
    /// as for `launch_gather`).
    fn model_args(&self, qtype: usize, n: usize) -> color_eyre::Result<ModelHead> {
        let lay = &self.w.layout;
        let (k, ff, n_head) = (self.k, self.ff, lay.head.len());
        ensure!(
            self.markers_only(),
            "model: the head inside the megakernel runs its last layer on the marker rows only"
        );
        ensure!(n == self.n, "model: a head of {} rows after {n}", self.n);
        ensure!(
            n_head > 0
                && self.w.head_table.len()
                    == n_head * crate::weights::HEAD_WORDS + crate::weights::HEAD_TAIL_WORDS,
            "model: no head table for {n_head} head layers"
        );
        ensure!(
            (qtype + 1) * D <= lay.type_emb.len,
            "model: no type embedding {qtype}"
        );
        ensure!(
            k <= MAX_MARKERS && k <= self.x_m.len() / D && k <= self.markers.len(),
            "model: {k} markers, the buffers have room for {}",
            self.x_m.len() / D
        );
        ensure!(
            ff > 0 && ff.is_multiple_of(64) && ff <= 2304 && lay.final_norm.len == D,
            "model: a head of width {ff}"
        );
        ensure!(
            lay.head.iter().all(|h| {
                h.in_proj.len == 3 * D * D
                    && h.out_proj.len == D * D
                    && h.linear1.len == ff * D
                    && h.linear2.len == D * ff
            }) && lay.scorer.lin1.len == D * D
                && lay.scorer.lin2.len == D,
            "model: the head's weights aren't the shapes it runs"
        );
        // (rows, columns, K, configuration) per GEMM, in `ModelHead::mis`' order.
        let gemms = [
            (n, 3 * D, D, self.config(3 * D, D)),
            (n, D, D, self.config(D, D)),
            (n, ff, D, self.config(ff, D)),
            (n, D, ff, self.config(D, ff)),
            (k, D, D, self.config_markers(D, D)),
            (k, ff, D, self.config_markers(ff, D)),
            (k, D, ff, self.config_markers(D, ff)),
            (k, D, D, self.config_markers(D, D)),
        ];
        let sc = self.scratch;
        let mut tasks = n.div_ceil(4).max(n.div_ceil(64) * 6);
        let (mut mis, mut splits) = ([0u32; 8], [0u32; 8]);
        for (g, &(rows, cols, depth, cfg)) in gemms.iter().enumerate() {
            let mi = if cfg.shape == gemm::Shape::S32 { 1 } else { 2 };
            let bm = 32 * mi as usize;
            let tiles = (cols / 64) * rows.div_ceil(bm);
            ensure!(
                (1..=4).contains(&cfg.splits)
                    && cfg.splits as usize <= depth / 32
                    && (cfg.splits == 1
                        || (tiles * cfg.splits as usize * bm * 64 <= sc.ws.len()
                            && tiles <= sc.counters.len())),
                "model: the head's GEMM {g} ({cfg}) doesn't fit the split-K scratch"
            );
            (mis[g], splits[g]) = (mi, cfg.splits);
            tasks = tasks.max(tiles * cfg.splits as usize);
        }
        let s = self.stream;
        Ok(ModelHead {
            head: gemm::ptr(s, &self.w.head_table),
            hbuf: gemm::ptr(s, &self.table),
            n_head: n_head as u32,
            qtype: qtype as u32,
            k: k as u32,
            ff: ff as u32,
            mis: pack_nibbles(&mis),
            splits: pack_nibbles(&splits),
            tasks,
            // 1 before the input, 5 per layer, 1 more in the last (the gather), 2 for the scorer.
            barriers: 5 * n_head as u32 + 4,
        })
    }

    /// The head's input from the encoder's output `x_enc` (before its final norm): the final
    /// norm, plus the embedding of question type `qtype`.
    pub fn launch_input(&mut self, x_enc: &CudaSlice<f16>, qtype: usize) -> color_eyre::Result<()> {
        self.launch_norm_add(x_enc, qtype, 0, self.n)
    }

    /// A batch's input (`set_batch`): `launch_input` on each request's rows, with its question
    /// type (`qtypes`, one per request).
    pub fn launch_input_batch(
        &mut self,
        x_enc: &CudaSlice<f16>,
        qtypes: &[usize],
    ) -> color_eyre::Result<()> {
        ensure!(
            qtypes.len() == self.requests.len(),
            "head batch: {} question types for {} requests",
            qtypes.len(),
            self.requests.len()
        );
        let mut r0 = 0;
        for i in 0..qtypes.len() {
            let rows = self.requests[i].0;
            self.launch_norm_add(x_enc, qtypes[i], r0, rows)?;
            r0 += rows;
        }
        Ok(())
    }

    /// norm_add on rows r0..r0 + n of the stream, with question type `qtype`'s embedding.
    fn launch_norm_add(
        &mut self,
        x_enc: &CudaSlice<f16>,
        qtype: usize,
        r0: usize,
        n: usize,
    ) -> color_eyre::Result<()> {
        // The encoder's buffer may be bigger than the request: its rows r0..r0 + n.
        color_eyre::eyre::ensure!(
            n > 0 && r0 + n <= self.n && x_enc.len() >= (r0 + n) * D,
            "head: the encoder output has no rows {r0}..{}",
            r0 + n
        );
        let x_enc = x_enc.slice(r0 * D..(r0 + n) * D);
        let lay = &self.w.layout;
        color_eyre::eyre::ensure!(
            (qtype + 1) * D <= lay.type_emb.len,
            "head: no type embedding {qtype}"
        );
        let gamma = self.w.f32.slice(lay.final_norm.range());
        let te = self
            .w
            .f32
            .slice(lay.type_emb.start + qtype * D..lay.type_emb.start + (qtype + 1) * D);
        let (gamma_len, te_len, x_len) = (gamma.len() as u64, te.len() as u64, x_enc.len() as u64);
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(4) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (mut x, mut stats_a) = (
            self.x.slice_mut(r0 * D..(r0 + n) * D),
            self.stats_a.slice_mut(2 * r0..2 * (r0 + n)),
        );
        let mut launch = self.stream.launch_builder(&self.kernels.norm_add);
        // norm_add(x: &[f16], gamma: &[f32], add: &[f32], eps: f32, out: *mut f16, stats: *mut f32)
        launch
            .arg(&x_enc)
            .arg(&x_len)
            .arg(&gamma)
            .arg(&gamma_len)
            .arg(&te)
            .arg(&te_len)
            .arg(&self.eps)
            .arg(&mut x)
            .arg(&mut stats_a);
        // SAFETY: x_enc and out are [n, D] and stats has 2n values; gamma and the type embedding
        // are D-long weight spans (16-byte aligned: the type embedding's rows are 1536 bytes into
        // a 128-byte aligned span); blocks of 128 threads, one warp per row.
        let stream = self.stream;
        crate::flame::around(
            stream,
            || "norm_add".into(),
            || unsafe { launch.launch(cfg) },
        )?;
        Ok(())
    }

    /// Queues head layer `l` (on the marker rows if it is the last and `markers_only`).
    pub fn launch_layer(&mut self, l: usize) -> color_eyre::Result<()> {
        if l + 1 == self.w.layout.head.len() && self.markers_only() {
            return self.launch_layer_markers(l);
        }
        let lay = &self.w.layout.head[l];
        let (f16s, f32s) = (&self.w.f16, &self.w.f32);
        let (n, ff) = (self.n, self.ff);
        let gemm =
            |g: Gemm, cfg| gemm::launch(self.stream, &self.kernels.gemm, self.scratch, cfg, g);

        let (w, colsum, bias) = (
            f16s.slice(lay.in_proj.range()),
            f32s.slice(lay.in_proj_colsum.range()),
            f32s.slice(lay.in_proj_b.range()),
        );
        let cfg = self.config(3 * D, D);
        {
            let (x, stats_a) = (self.x.slice(..n * D), self.stats_a.slice(..2 * n));
            let (mut qkv, mut zero) = (
                self.qkv.slice_mut(..n * 3 * D),
                self.stats_b.slice_mut(..2 * n),
            );
            gemm(
                Gemm {
                    epi: Epilogue::LnBias,
                    a: &x,
                    w: &w,
                    k: D,
                    c: &mut qkv,
                    ln: Some(LnInputs {
                        stats: &stats_a,
                        colsum: &colsum,
                        eps: HEAD_LN_EPS,
                    }),
                    rope: None,
                    bias: Some(&bias),
                    stats_out: None,
                    zero: Some(&mut zero),
                },
                cfg,
            )?;
        }
        if self.is_batch() {
            crate::attn::launch_seg(
                self.stream,
                &self.kernels.attention_seg,
                &self.qkv.slice(..n * 3 * D),
                &mut self.o.slice_mut(..n * D),
                0,
                &self.bounds.slice(..2 * n),
            )?;
        } else {
            crate::attn::launch(
                self.stream,
                &self.kernels.attention,
                &self.qkv.slice(..n * 3 * D),
                &mut self.o.slice_mut(..n * D),
                0,
            )?;
        }

        let (w, bias) = (
            f16s.slice(lay.out_proj.range()),
            f32s.slice(lay.out_proj_b.range()),
        );
        let cfg = self.config(D, D);
        {
            let o = self.o.slice(..n * D);
            let (mut x, mut stats) = (self.x.slice_mut(..n * D), self.stats_b.slice_mut(..2 * n));
            gemm(
                Gemm {
                    epi: Epilogue::BiasResStats,
                    a: &o,
                    w: &w,
                    k: D,
                    c: &mut x,
                    ln: None,
                    rope: None,
                    bias: Some(&bias),
                    stats_out: Some(&mut stats),
                    zero: None,
                },
                cfg,
            )?;
        }

        let (w, colsum, bias) = (
            f16s.slice(lay.linear1.range()),
            f32s.slice(lay.linear1_colsum.range()),
            f32s.slice(lay.linear1_b.range()),
        );
        let cfg = self.config(ff, D);
        {
            let (x, stats_b) = (self.x.slice(..n * D), self.stats_b.slice(..2 * n));
            let (mut f, mut zero) = (self.f.slice_mut(..n * ff), self.stats_a.slice_mut(..2 * n));
            gemm(
                Gemm {
                    epi: Epilogue::LnBiasRelu,
                    a: &x,
                    w: &w,
                    k: D,
                    c: &mut f,
                    ln: Some(LnInputs {
                        stats: &stats_b,
                        colsum: &colsum,
                        eps: HEAD_LN_EPS,
                    }),
                    rope: None,
                    bias: Some(&bias),
                    stats_out: None,
                    zero: Some(&mut zero),
                },
                cfg,
            )?;
        }

        let (w, bias) = (
            f16s.slice(lay.linear2.range()),
            f32s.slice(lay.linear2_b.range()),
        );
        let cfg = self.config(D, ff);
        let f = self.f.slice(..n * ff);
        let (mut x, mut stats) = (self.x.slice_mut(..n * D), self.stats_a.slice_mut(..2 * n));
        gemm(
            Gemm {
                epi: Epilogue::BiasResStats,
                a: &f,
                w: &w,
                k: ff,
                c: &mut x,
                ln: None,
                rope: None,
                bias: Some(&bias),
                stats_out: Some(&mut stats),
                zero: None,
            },
            cfg,
        )
    }

    /// Copies the marker rows of `qkv` and of the stream `x` into `qkv_m` and `x_m`.
    fn launch_gather(&mut self) -> color_eyre::Result<()> {
        let k = self.k;
        let (qkv_w, x_w) = ((3 * D) as u32, D as u32);
        let s = self.stream;
        let (qkv, x) = (gemm::ptr(s, &self.qkv), gemm::ptr(s, &self.x));
        let (qkv_m, x_m) = (gemm::ptr(s, &self.qkv_m), gemm::ptr(s, &self.x_m));
        let k_len = k as u64;
        let cfg = LaunchConfig {
            grid_dim: (k.div_ceil(4) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = s.launch_builder(&self.kernels.gather_rows);
        // gather_rows(rows: &[u32], a: *const u16, a_w: u32, a_out: *mut u16, b: *const u16,
        // b_w: u32, b_out: *mut u16)
        launch
            .arg(&self.markers)
            .arg(&k_len)
            .arg(&qkv)
            .arg(&qkv_w)
            .arg(&qkv_m)
            .arg(&x)
            .arg(&x_w)
            .arg(&x_m);
        // SAFETY: the markers are rows < n (checked by `new`'s caller, see `engine::launch`) of
        // qkv ([n, 3·D]) and x ([n, D]); qkv_m and x_m have K rows of the same widths (multiples
        // of 8, so 16-byte chunks; cudarc allocations, 16-byte aligned); blocks of 128 threads,
        // one warp per marker.
        crate::flame::around(
            s,
            || "gather_rows".into(),
            || unsafe { launch.launch(cfg) },
        )?;
        Ok(())
    }

    /// Queues head layer `l` on the marker rows: in_proj on every row (the keys and values),
    /// then the marker rows of qkv and of the stream into `qkv_m`, `x_m`, and attention,
    /// out_proj, linear1, linear2 on those (the stream's marker rows in `x_m`, statistics in
    /// `stats_b_m`, `stats_a_m`).
    pub fn launch_layer_markers(&mut self, l: usize) -> color_eyre::Result<()> {
        let wts: &'a GpuWeights = self.w;
        let lay = &wts.layout.head[l];
        let (f16s, f32s) = (&wts.f16, &wts.f32);
        let (n, k, ff) = (self.n, self.k, self.ff);
        let gemm =
            |g: Gemm, cfg| gemm::launch(self.stream, &self.kernels.gemm, self.scratch, cfg, g);

        // in_proj on every row (the keys and values), clearing the compact rows' statistics.
        let (w, colsum, bias) = (
            f16s.slice(lay.in_proj.range()),
            f32s.slice(lay.in_proj_colsum.range()),
            f32s.slice(lay.in_proj_b.range()),
        );
        let cfg = self.config(3 * D, D);
        {
            let (x, stats_a) = (self.x.slice(..n * D), self.stats_a.slice(..2 * n));
            let (mut qkv, mut zero) = (
                self.qkv.slice_mut(..n * 3 * D),
                self.stats_b_m.slice_mut(..2 * k),
            );
            gemm(
                Gemm {
                    epi: Epilogue::LnBias,
                    a: &x,
                    w: &w,
                    k: D,
                    c: &mut qkv,
                    ln: Some(LnInputs {
                        stats: &stats_a,
                        colsum: &colsum,
                        eps: HEAD_LN_EPS,
                    }),
                    rope: None,
                    bias: Some(&bias),
                    stats_out: None,
                    zero: Some(&mut zero),
                },
                cfg,
            )?;
        }
        self.launch_gather()?;
        if self.is_batch() {
            crate::attn::launch_rows_seg(
                self.stream,
                &self.kernels.attention_rows_seg,
                &self.qkv_m.slice(..k * 3 * D),
                &self.qkv.slice(..n * 3 * D),
                &mut self.o_m.slice_mut(..k * D),
                &self.marker_bounds.slice(..2 * k),
            )?;
        } else {
            crate::attn::launch_rows(
                self.stream,
                &self.kernels.attention_rows,
                &self.qkv_m.slice(..k * 3 * D),
                &self.qkv.slice(..n * 3 * D),
                &mut self.o_m.slice_mut(..k * D),
            )?;
        }

        let (w, bias) = (
            f16s.slice(lay.out_proj.range()),
            f32s.slice(lay.out_proj_b.range()),
        );
        let cfg = self.config_markers(D, D);
        {
            let o = self.o_m.slice(..k * D);
            let (mut x, mut stats) = (
                self.x_m.slice_mut(..k * D),
                self.stats_b_m.slice_mut(..2 * k),
            );
            gemm(
                Gemm {
                    epi: Epilogue::BiasResStats,
                    a: &o,
                    w: &w,
                    k: D,
                    c: &mut x,
                    ln: None,
                    rope: None,
                    bias: Some(&bias),
                    stats_out: Some(&mut stats),
                    zero: None,
                },
                cfg,
            )?;
        }

        let (w, colsum, bias) = (
            f16s.slice(lay.linear1.range()),
            f32s.slice(lay.linear1_colsum.range()),
            f32s.slice(lay.linear1_b.range()),
        );
        let cfg = self.config_markers(ff, D);
        {
            let (x, stats_b) = (self.x_m.slice(..k * D), self.stats_b_m.slice(..2 * k));
            let (mut f, mut zero) = (
                self.f_m.slice_mut(..k * ff),
                self.stats_a_m.slice_mut(..2 * k),
            );
            gemm(
                Gemm {
                    epi: Epilogue::LnBiasRelu,
                    a: &x,
                    w: &w,
                    k: D,
                    c: &mut f,
                    ln: Some(LnInputs {
                        stats: &stats_b,
                        colsum: &colsum,
                        eps: HEAD_LN_EPS,
                    }),
                    rope: None,
                    bias: Some(&bias),
                    stats_out: None,
                    zero: Some(&mut zero),
                },
                cfg,
            )?;
        }

        let (w, bias) = (
            f16s.slice(lay.linear2.range()),
            f32s.slice(lay.linear2_b.range()),
        );
        let cfg = self.config_markers(D, ff);
        let f = self.f_m.slice(..k * ff);
        let (mut x, mut stats) = (
            self.x_m.slice_mut(..k * D),
            self.stats_a_m.slice_mut(..2 * k),
        );
        gemm(
            Gemm {
                epi: Epilogue::BiasResStats,
                a: &f,
                w: &w,
                k: ff,
                c: &mut x,
                ln: None,
                rope: None,
                bias: Some(&bias),
                stats_out: Some(&mut stats),
                zero: None,
            },
            cfg,
        )
    }

    /// Queues the scorer: y = GELU(LN(x) · lin1ᵀ + b) on every row (or on the marker rows,
    /// `x_m` → `y_m`, with `markers_only`), then the logits of the marker rows.
    pub fn launch_score(&mut self) -> color_eyre::Result<()> {
        let sc = &self.w.layout.scorer;
        let (w, colsum, bias) = (
            self.w.f16.slice(sc.lin1.range()),
            self.w.f32.slice(sc.lin1_colsum.range()),
            self.w.f32.slice(sc.lin1_b.range()),
        );
        let m = self.markers_only();
        let cfg = match m {
            true => self.config_markers(D, D),
            false => self.config(D, D),
        };
        // Rows of the scorer: all n, or the k compact ones.
        let n = if m { self.k } else { self.n };
        {
            let (x, stats, mut y) = match m {
                true => (
                    self.x_m.slice(..n * D),
                    self.stats_a_m.slice(..2 * n),
                    self.y_m.slice_mut(..n * D),
                ),
                false => (
                    self.x.slice(..n * D),
                    self.stats_a.slice(..2 * n),
                    self.y.slice_mut(..n * D),
                ),
            };
            gemm::launch(
                self.stream,
                &self.kernels.gemm,
                self.scratch,
                cfg,
                Gemm {
                    epi: Epilogue::LnBiasGelu,
                    a: &x,
                    w: &w,
                    k: D,
                    c: &mut y,
                    ln: Some(LnInputs {
                        stats: &stats,
                        colsum: &colsum,
                        eps: HEAD_LN_EPS,
                    }),
                    rope: None,
                    bias: Some(&bias),
                    stats_out: None,
                    zero: None,
                },
            )?;
        }

        let (y, rows) = match m {
            true => (&self.y_m, &self.iota),
            false => (&self.y, &self.markers),
        };
        let k = self.k;
        let lin2 = self.w.f16.slice(sc.lin2.range());
        color_eyre::eyre::ensure!(lin2.len() == D, "head: the scorer's lin2 isn't [1, {D}]");
        let (y_len, w_len, k_len) = ((n * D) as u64, D as u64, k as u64);
        let cfg = LaunchConfig {
            grid_dim: (k.div_ceil(4).max(1) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.score);
        // score(y: &[f16], w: &[f16], b: f32, markers: &[u32], logits: *mut f32)
        launch
            .arg(y)
            .arg(&y_len)
            .arg(&lin2)
            .arg(&w_len)
            .arg(&sc.lin2_b)
            .arg(rows)
            .arg(&k_len)
            .arg(&mut self.logits);
        // (markers, iota and logits may be bigger than k; the kernel is given k.)
        // SAFETY: y has n rows of D (all rows, or the k compact marker rows), lin2 D values,
        // logits one per marker (k of them in the buffers); the rows are < n (the markers:
        // checked by the caller, `engine::launch`, `main`; or 0..k over k rows); blocks of 128
        // threads, one warp per marker.
        let stream = self.stream;
        crate::flame::around(stream, || "score".into(), || unsafe { launch.launch(cfg) })?;
        Ok(())
    }

    /// The whole head from the encoder's output: the logits, one per marker.
    pub fn run(&mut self, x_enc: &CudaSlice<f16>, qtype: usize) -> color_eyre::Result<Vec<f32>> {
        self.launch_all(x_enc, qtype)?;
        Ok(self.stream.clone_dtoh(&self.logits_view())?)
    }

    /// Queues the whole head.
    pub fn launch_all(&mut self, x_enc: &CudaSlice<f16>, qtype: usize) -> color_eyre::Result<()> {
        self.launch_input(x_enc, qtype)?;
        self.launch_rest()
    }

    /// Queues the whole head of a batch (`set_batch`), each request with its question type: the
    /// logits of every request's markers, in order.
    pub fn launch_all_batch(
        &mut self,
        x_enc: &CudaSlice<f16>,
        qtypes: &[usize],
    ) -> color_eyre::Result<()> {
        self.launch_input_batch(x_enc, qtypes)?;
        self.launch_rest()
    }

    /// The head layers and the scorer.
    fn launch_rest(&mut self) -> color_eyre::Result<()> {
        for l in 0..self.w.layout.head.len() {
            self.launch_layer(l)?;
        }
        self.launch_score()
    }
}

/// Four bits per value, the first lowest (the megakernel's `mis` / `splits` / `hmis` / ...).
fn pack_nibbles(v: &[u32]) -> u32 {
    v.iter().rev().fold(0, |a, &x| (a << 4) | x)
}

/// The megakernel's head arguments (`GpuHead::model_args`); all zero (`head` null): no head.
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelHead {
    /// `GpuWeights::head_table`, `HeadBuffers::table`.
    head: u64,
    hbuf: u64,
    n_head: u32,
    qtype: u32,
    k: u32,
    ff: u32,
    /// Tile heights (MI: 1 or 2) and splits of in_proj, out_proj, linear1, linear2, then the
    /// marker rows' out_proj, linear1, linear2 and scorer lin1, 4 bits each.
    mis: u32,
    splits: u32,
    /// The most tasks of any head phase, and the head's grid barriers.
    tasks: usize,
    barriers: u32,
}

/// How the layer kernel cuts a layer into tasks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerPlan {
    /// The tile height (32, 64 or 128 rows) of qkv, wo, wi and wo_mlp.
    pub bm: [usize; 4],
    /// Their tile width (64 columns, or 128 with 128 rows).
    pub bn: [usize; 4],
    /// Their split-K (1-4).
    pub splits: [u32; 4],
    /// Key ranges per attention tile (64 queries, head; 1-6), in global and in sliding-window
    /// layers.
    pub kv: [u32; 2],
}

impl std::fmt::Display for LayerPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names = ["qkv", "wo", "wi", "wo_mlp"];
        for (g, name) in names.iter().enumerate() {
            match self.bn[g] {
                64 => write!(f, "{name} {}/{} ", self.bm[g], self.splits[g])?,
                bn => write!(f, "{name} {}x{bn}/{} ", self.bm[g], self.splits[g])?,
            }
        }
        write!(f, "kv {}/{}", self.kv[0], self.kv[1])
    }
}

/// The tiles (rows, columns) the layer kernel and the megakernel have: 32 × 64 and 64 × 64
/// (`gemm_tile`'s MI 1 and 2 on 4 warps), and in GLiDE's builds 128 × 64 (MI 4) and 128 × 128
/// (MI 4, NJ 8: 64 × 64 per warp); Julia-1's builds leave those out, its widths having too few
/// column tiles to need them. The kernels' tile code (`LayerPlan::codes`) is BM·BN / 2048.
#[cfg(not(feature = "glide"))]
pub const TILES: &[(usize, usize)] = &[(32, 64), (64, 64)];
#[cfg(feature = "glide")]
pub const TILES: &[(usize, usize)] = &[(32, 64), (64, 64), (128, 64), (128, 128)];

impl LayerPlan {
    /// The layer kernel's and the megakernel's other plans to check besides the default: mixed tile
    /// heights, split-K in every GEMM, attention's key blocks in ranges (more ranges than blocks too,
    /// which leaves some empty); in GLiDE's builds also the 128 × 64 and 128 × 128 tiles, split
    /// and not, beside 64-row ones.
    pub fn others(default: LayerPlan) -> Vec<LayerPlan> {
        let mut plans = vec![
            LayerPlan {
                bm: [64, 32, 64, 32],
                bn: [64; 4],
                splits: [2, 3, 1, 4],
                kv: [2, 3],
            },
            LayerPlan {
                bm: [32, 64, 32, 64],
                bn: [64; 4],
                splits: [1, 2, 2, 1],
                kv: [4, 2],
            },
            LayerPlan {
                kv: [6, 1],
                ..default
            },
        ];
        if cfg!(feature = "glide") {
            plans.push(LayerPlan {
                bm: [128, 128, 128, 64],
                bn: [128, 128, 64, 64],
                splits: [1, 2, 3, 1],
                kv: [1, 1],
            });
            plans.push(LayerPlan {
                bm: [128, 64, 128, 128],
                bn: [64, 64, 128, 128],
                splits: [2, 1, 1, 4],
                kv: [2, 1],
            });
        }
        plans
    }

    /// The kernels' tile code of each GEMM (`ptile` in kernels/src/main.rs): BM·BN / 2048.
    pub fn codes(&self) -> [u32; 4] {
        std::array::from_fn(|g| (self.bm[g] * self.bn[g] / 2048) as u32)
    }
}

/// The tile (one of `TILES` that divides `cols`) and split-K (1-4, at least 3 K steps per split
/// as `gemm::splits`) with the lowest `phase_cost` for a layer-kernel GEMM phase.
pub fn gemm_plan(
    n: usize,
    cols: usize,
    k: usize,
    sms: usize,
    per_sm: usize,
) -> ((usize, usize), u32) {
    let cost = |&(t, z): &((usize, usize), u32)| phase_cost(n, cols, k, t, z, sms, per_sm);
    TILES
        .iter()
        .copied()
        .filter(|&(_, bn)| cols % bn == 0)
        .flat_map(|t| (1..=4).map(move |z| (t, z)))
        .filter(|&(_, z)| k / 32 / z as usize >= 3)
        .min_by(|a, b| cost(a).total_cmp(&cost(b)))
        .unwrap()
}

/// GLiDE's layer-kernel GEMM plan: `gemm::choose_glide`'s per-SM work model over the
/// persistent kernels' tiles (the work of the busiest SM, ⌈tiles / SMs⌉·BM·BN, over the tile's
/// efficiency), the first of equals (the smaller tile) winning, and its split-K rule. Fitted to
/// plan sweeps on the A500 (16 SMs, 600 MHz lock, 20 W cap; 128-1024 tokens; tasks in grouped
/// order: runs/glide/RTX-A500-Laptop-GPU/layer-tiles-2026-11-21), where it is within about 1%
/// of each length's best plan:
/// - 32- and 64-row tiles lose by more than in the per-step kernels (qkv at 370 tokens: 49.6
///   and 45.8 against 44.7 ms per encoder with 128 rows), so they win only when the bigger
///   tiles would leave SMs idle;
/// - 128 × 128 only with at least three row tiles (over 256 tokens): it wins at long inputs
///   (wo_mlp at 1024 tokens: 117.1 against 120.6 ms with 128 × 64) and is even at 370, but
///   loses at 256 (all three GEMMs on 128 × 64: 30.1 against 32.2 ms per encoder). At 30 W,
///   40 requests of 150-300 tokens: layer kernel 32.1 against 33.7 ms each with 128 × 128
///   allowed everywhere, megakernel 32.6 against 34.5. (Under the 20 W cap a rule of four row
///   tiles had measured 2-3% slower on longer requests, within the cap's thermal drift.) Never
///   for qkv (`rope`): its RoPE epilogues spill in the persistent kernels' 128 × 128 tile
///   (121.2 against 117.0 ms at 1024 tokens).
pub fn gemm_plan_glide(n: usize, cols: usize, k: usize, sms: usize, rope: bool) -> ((usize, usize), u32) {
    const EFF: [((usize, usize), f64); 4] =
        [((32, 64), 0.45), ((64, 64), 0.65), ((128, 64), 0.8), ((128, 128), 0.88)];
    let work = |(bm, bn): (usize, usize)| ((cols / bn) * n.div_ceil(bm)).div_ceil(sms) * bm * bn;
    let (tile, _) = EFF
        .iter()
        .filter(|&&(t, _)| TILES.contains(&t) && cols % t.1 == 0)
        .filter(|&&(t, _)| t.1 != 128 || (!rope && n.div_ceil(128) >= 3))
        .map(|&(t, e)| (t, work(t) as f64 / e))
        .fold(None, |best: Option<((usize, usize), f64)>, (t, c)| match best {
            Some((_, b)) if b <= c => best,
            _ => Some((t, c)),
        })
        .unwrap();
    let tiles = (cols / tile.1) * n.div_ceil(tile.0);
    let splits = if 2 * tiles > sms { 1 } else { 4 };
    (tile, splits.min((k / 32 / 3).max(1) as u32))
}

/// The estimated time (µs) of a layer-kernel GEMM phase, `n` rows × `cols` × `k`, in tiles of
/// `bm` rows with `z` K splits, on `sms` SMs with `per_sm` blocks each: the slowest SM's.
///
/// Fitted to plan sweeps on the 2080 Ti (each GEMM's 8 tile heights × splits, at 9
/// lengths from 72 to 607 tokens): it picks the measured best (or a tie) in 30 of the 36
/// cases, and is at most 1.6 µs per layer slower in the others (2.7 µs per layer summed over
/// the 36); also an earlier sweep's best in 7 of 8. A task (one tile, or one split of it) takes 5 µs
/// (10 with 64-row tiles: twice the epilogue and the first loads) plus 0.35 µs per 32-deep K
/// step, the steps waiting mostly on L2 latency; c tasks at once on one SM take
/// 1 + 0.2·(c − 1) times one task (the second block per SM mostly fills the first one's
/// waits); tiles split z ways add 0.4 µs per split and 32 rows for the block that sums the
/// partials. Tasks go to SMs round-robin, so the busiest SM has ⌈tasks / SMs⌉.
pub fn phase_cost(
    n: usize,
    cols: usize,
    k: usize,
    (bm, bn): (usize, usize),
    z: u32,
    sms: usize,
    per_sm: usize,
) -> f64 {
    let tasks = (cols / bn) * n.div_ceil(bm) * z as usize;
    let steps = (k / 32) as f64 / z as f64;
    // 128-row and 128-column tiles (GLiDE's builds) by extension, unfitted.
    let task = (5.0 * (bm / 32) as f64 + 0.35 * steps) * (bn / 64) as f64;
    let at_once = |c: usize| 1.0 + 0.2 * (c as f64 - 1.0);
    let on_sm = tasks.div_ceil(sms);
    let (rounds, rest) = (on_sm / per_sm, on_sm % per_sm);
    let mut t = rounds as f64 * at_once(per_sm) * task;
    if rest > 0 {
        t += at_once(rest) * task;
    }
    if z > 1 {
        t += 0.4 * z as f64 * (bm / 32) as f64 * (bn / 64) as f64;
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `gemm_plan` on the 2080 Ti (68 SMs, 2 blocks each) against the plan sweeps: the
    /// measured best of each GEMM at 72, 363 and 512 tokens, except wo_mlp at 72 (measured 32/4,
    /// 0.3 µs per layer faster than this 32/3). Julia-1's shapes (D = 384).
    #[cfg(not(feature = "glide"))]
    #[test]
    fn plan_matches_the_sweeps() {
        let (inter, sms, per_sm) = (1152, 68, 2);
        let shapes = [(3 * D, D), (D, D), (2 * inter, D), (D, inter)];
        let picks = |n: usize| shapes.map(|(cols, k)| {
            let ((bm, _), z) = gemm_plan(n, cols, k, sms, per_sm);
            (bm, z)
        });
        assert_eq!(picks(72), [(32, 1), (32, 3), (32, 1), (32, 3)]);
        assert_eq!(picks(363), [(64, 1), (32, 1), (64, 1), (64, 3)]);
        assert_eq!(picks(512), [(64, 1), (32, 1), (64, 1), (32, 1)]);
    }
}
