//! The tensor-core GEMM's host side (kernels/src/gemm.rs is the device side): which kernel
//! and launch shape to use, the split-K scratch buffers, and the launch itself.

use std::sync::Arc;

use color_eyre::eyre::{ensure, eyre};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr,
    LaunchConfig, PushKernelArg,
};
use half::f16;

/// Tile shapes: BM rows × BN columns per block, on WR × WC warps of 16·MI × 8·NJ each, with ST
/// pipeline stages (the device's `gemm!` invocations in kernels/src/main.rs: keep in step).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// 32 × 64 on 4 warps (2 × 2 of 16 × 32), 4 stages.
    S32,
    /// 64 × 64 on 4 warps (2 × 2 of 32 × 32), 4 stages.
    S64,
    /// 128 × 64 on 4 warps (2 × 2 of 64 × 32), 4 stages.
    S128,
    /// 128 × 64 on 8 warps (4 × 2 of 32 × 32), 4 stages.
    S128w8,
    /// 128 × 128 on 4 warps (2 × 2 of 64 × 64), 3 stages: CUTLASS's 128x128_32x3.
    S128x128,
    /// 128 × 128 on 8 warps (2 × 4 of 64 × 32), 3 stages.
    S128x128w8,
    /// 256 × 128 on 8 warps (4 × 2 of 64 × 64), 3 stages: cuBLAS's 256x128_32x3.
    S256x128,
}

pub const SHAPES: [Shape; 7] = [
    Shape::S32,
    Shape::S64,
    Shape::S128,
    Shape::S128w8,
    Shape::S128x128,
    Shape::S128x128w8,
    Shape::S256x128,
];

/// Whether the kernels have `cp.async` (sm_80 and up): then the GEMM's main loop has the
/// shape's stages, else two (kernels/src/gemm.rs `smem_halves`).
pub(crate) const ASYNC_COPY: bool = cfg!(any(feature = "sm_80", feature = "sm_89", feature = "sm_120"));

impl Shape {
    pub fn bm(self) -> usize {
        match self {
            Self::S32 => 32,
            Self::S64 => 64,
            Self::S128 | Self::S128w8 | Self::S128x128 | Self::S128x128w8 => 128,
            Self::S256x128 => 256,
        }
    }

    pub fn bn(self) -> usize {
        match self {
            Self::S32 | Self::S64 | Self::S128 | Self::S128w8 => 64,
            Self::S128x128 | Self::S128x128w8 | Self::S256x128 => 128,
        }
    }

    fn threads(self) -> u32 {
        match self {
            Self::S128w8 | Self::S128x128w8 | Self::S256x128 => 256,
            _ => 128,
        }
    }

    fn stages(self) -> usize {
        match self {
            _ if !ASYNC_COPY => 2,
            Self::S32 | Self::S64 | Self::S128 | Self::S128w8 => 4,
            Self::S128x128 | Self::S128x128w8 | Self::S256x128 => 3,
        }
    }

    /// Dynamic shared memory per block: the stages of the BM × 32 A and BN × 32 W tiles.
    pub fn smem_bytes(self) -> usize {
        2 * self.stages() * (self.bm() + self.bn()) * 32
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::S32 => "32",
            Self::S64 => "64",
            Self::S128 => "128",
            Self::S128w8 => "128w8",
            Self::S128x128 => "128x128",
            Self::S128x128w8 => "128x128w8",
            Self::S256x128 => "256x128",
        }
    }

    /// The tile as rows × columns (w8: on 8 warps), for messages.
    pub fn label(self) -> String {
        let warps = if self.threads() == 256 { "w8" } else { "" };
        format!("{}x{}{warps}", self.bm(), self.bn())
    }
}

/// What the GEMM does around `a · wᵀ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Epilogue {
    /// `c = a · wᵀ`, then RoPE on the q and k thirds of c, over `prep::permute_rope`d weights
    /// (needs `rope`).
    Rope,
    /// `c = LayerNorm(a) · wᵀ`, with γ folded into `w` (needs `ln`), then RoPE as `Rope`.
    LnRope,
    /// `c = GeGLU(LayerNorm(a) · wᵀ)` over GeGLU-interleaved `w`; `c` is `[m, n/2]`.
    LnGeglu,
    /// `c += a · wᵀ` (the residual stream, in place), and each row's Σ and Σ² of the result are
    /// added to `stats_out`.
    ResStats,
    /// `c = LayerNorm(a) · wᵀ + bias`, the LayerNorm with a bias folded too
    /// (`prep::fold_layernorm_bias`): the head's in_proj.
    LnBias,
    /// `LnBias`, then ReLU: the head's linear1.
    LnBiasRelu,
    /// `LnBias`, then GELU: the scorer's first linear.
    LnBiasGelu,
    /// `c += a · wᵀ + bias`, with `ResStats`'s statistics: the head's out_proj and linear2.
    BiasResStats,
}

const EPILOGUES: [Epilogue; 8] = [
    Epilogue::Rope,
    Epilogue::LnRope,
    Epilogue::LnGeglu,
    Epilogue::ResStats,
    Epilogue::LnBias,
    Epilogue::LnBiasRelu,
    Epilogue::LnBiasGelu,
    Epilogue::BiasResStats,
];

impl Epilogue {
    pub fn name(self) -> &'static str {
        match self {
            Self::Rope => "rope",
            Self::LnRope => "lnrope",
            Self::LnGeglu => "lngeglu",
            Self::ResStats => "resstats",
            Self::LnBias => "lnbias",
            Self::LnBiasRelu => "lnbiasrelu",
            Self::LnBiasGelu => "lnbiasgelu",
            Self::BiasResStats => "biasresstats",
        }
    }

    fn index(self) -> usize {
        EPILOGUES.iter().position(|&e| e == self).unwrap()
    }

    fn ln(self) -> bool {
        matches!(
            self,
            Self::LnRope | Self::LnGeglu | Self::LnBias | Self::LnBiasRelu | Self::LnBiasGelu
        )
    }

    fn res(self) -> bool {
        matches!(self, Self::ResStats | Self::BiasResStats)
    }

    fn bias(self) -> bool {
        matches!(
            self,
            Self::LnBias | Self::LnBiasRelu | Self::LnBiasGelu | Self::BiasResStats
        )
    }
}

/// A launch configuration: tile shape and the number of K splits (1–4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub shape: Shape,
    pub splits: u32,
}

impl std::fmt::Display for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} split {}", self.shape.label(), self.splits)
    }
}

/// Every configuration, for sweeps.
pub fn configs() -> impl Iterator<Item = Config> {
    SHAPES
        .into_iter()
        .flat_map(|shape| (1..=4).map(move |splits| Config { shape, splits }))
}

/// The configuration for an m × n × k GEMM on a GPU with `sms` SMs. A rough rule from
/// GEMM microbenchmark sweeps (2080 Ti and 4070, m = 160–2048) and `--time` at m = 72: the smallest
/// tiles until there are enough rows to fill the GPU with bigger ones; no split-K while there
/// are more than half as many tiles as SMs (qkv and wi at m = 72: splitting only adds the
/// reduction), else 4 splits (wo and wo_mlp at m = 72: within 3% of the best on the 2080 Ti,
/// the best on the 4070), keeping each split ≥ 3 K steps. GPUs with more SMs than the 2080 Ti
/// get `choose_wide`. GLiDE-0.4B gets `choose_glide` everywhere: the row thresholds were fitted
/// to Julia-1's widths, and at GLiDE's (2.7× as many column tiles) they pick 32-row tiles up to
/// m = 200, 2.5× slower on the A500; and its sizes are where the 128-column tiles pay. Julia-1
/// keeps its fitted rules, with only the 64-column tiles (the new ones unmeasured on its GPUs).
/// `--time` sweeps every configuration for the request at hand.
pub fn choose(m: usize, n: usize, k: usize, sms: usize) -> Config {
    if cfg!(feature = "glide") {
        return choose_glide(m, n, k, sms);
    }
    if sms > FITTED_SMS {
        return choose_wide(m, n, k, sms);
    }
    let shape = match m {
        ..=200 => Shape::S32,
        201..=400 => Shape::S64,
        _ => Shape::S128w8,
    };
    Config {
        shape,
        splits: splits(m, n, k, shape.bm(), sms),
    }
}

/// The most SMs `choose`'s fixed row thresholds were fitted on (the 2080 Ti).
const FITTED_SMS: usize = 68;

/// `choose` on GPUs with more SMs, fitted to `--time`'s sweeps on the RTX PRO 5000 Blackwell (110
/// SMs, m = 72–1024; `JULIA_CUDA_SWEEP_ROWS`), where the fixed row thresholds picked a bigger
/// tile than the fastest from m = 201 on (at m = 363: 33.3 µs per layer's four GEMMs against
/// 28.4). The smallest tiles whose count is at most three per SM (wi at m = 512: 288 tiles of
/// 64 rows 10.6 µs, 576 of 32 rows 12.9; the sweeps put the boundary between 288 and 360);
/// `splits`'s rule, except that a long K (≥ 24 steps: wo_mlp) is split as far as three blocks per
/// SM allow (wo_mlp at m = 363: 72 tiles, 4 splits 8.2 µs, 3 splits 7.9, none 11.6; at m = 768:
/// 144 tiles, 2 splits 11.1, none 13.1). Each pick was within 3% of the sweep's fastest there
/// but wo at m = 160 (4 splits 5.0 µs, 3 splits 4.5).
fn choose_wide(m: usize, n: usize, k: usize, sms: usize) -> Config {
    let slots = 3 * sms;
    let tiles = |bm: usize| (n / 64) * m.div_ceil(bm);
    let shape = [Shape::S32, Shape::S64]
        .into_iter()
        .find(|s| tiles(s.bm()) <= slots)
        .unwrap_or(Shape::S128w8);
    let t = tiles(shape.bm());
    let mut splits = splits(m, n, k, shape.bm(), sms);
    if splits == 1 && k / 32 >= 24 {
        splits = ((slots / t).clamp(1, 4) as u32).min((k / 32 / 3).max(1) as u32);
    }
    Config { shape, splits }
}

/// `choose` for GLiDE-0.4B, with the CUTLASS-style tiles (`cp.async` pipeline, fragment double
/// buffering, 64 × 64 warp tiles), fitted to `glide-cuda --sweep` on the A500 (16 SMs, 600 MHz,
/// m = 32–1024): the tile whose busiest SM has the least work, ⌈tiles / SMs⌉ · BM · BN, divided
/// by the tile's efficiency (32 × 64 0.7, 128 × 64 0.8, 128 × 128 1, 256 × 128 1.05; 64 × 64 and
/// the other 8-warp tiles never won by much). Across the sweeps a layer's four GEMMs were within
/// 1.6% of the fastest configuration in total, 7% at worst (m = 128); against `choose_wide`'s
/// 64-column tiles, 1785 µs against 2329 at m = 512 and 3586 against 5480 at m = 1024 (cuBLAS:
/// 1871 and 3520–3616). Small m reads W from DRAM whatever the tile (25 MB a layer at ~96 GB/s),
/// and there 32-row tiles, with the most blocks in flight, were fastest. Split-K as `splits`
/// (none in the sweeps' best picks from m = 32 up, the split partials cost ~25 µs).
fn choose_glide(m: usize, n: usize, k: usize, sms: usize) -> Config {
    const TILES: [(Shape, f64); 4] = [
        (Shape::S32, 0.7),
        (Shape::S128, 0.8),
        (Shape::S128x128, 1.0),
        (Shape::S256x128, 1.05),
    ];
    let work = |s: Shape| {
        let tiles = (n / s.bn()) * m.div_ceil(s.bm());
        tiles.div_ceil(sms) * s.bm() * s.bn()
    };
    let (shape, _) = TILES
        .into_iter()
        .filter(|(s, _)| n.is_multiple_of(s.bn()))
        .map(|(s, e)| (s, work(s) as f64 / e))
        // The first of equals: the smaller tile.
        .fold(None, |best: Option<(Shape, f64)>, (s, c)| match best {
            Some((_, b)) if b <= c => best,
            _ => Some((s, c)),
        })
        .expect("n is a multiple of 64");
    let tiles = (n / shape.bn()) * m.div_ceil(shape.bm());
    let splits = if 2 * tiles > sms { 1 } else { 4 };
    Config {
        shape,
        splits: splits.min((k / 32 / 3).max(1) as u32),
    }
}

/// `choose`'s split-K count for tiles of `bm` rows: none while there are more than half as many
/// tiles as SMs, else 4, keeping each split ≥ 3 K steps.
pub fn splits(m: usize, n: usize, k: usize, bm: usize, sms: usize) -> u32 {
    let tiles = (n / 64) * m.div_ceil(bm);
    // Strictly more: at 2·tiles == sms (wo and wo_mlp on the 4070's 36 SMs) splitting wins.
    let splits = if 2 * tiles > sms { 1 } else { 4 };
    splits.min((k / 32 / 3).max(1) as u32)
}

/// The GEMM kernels (shapes × 8 epilogues).
pub struct GemmKernels {
    fns: Vec<CudaFunction>,
}

impl GemmKernels {
    /// Loads them, allowing each its shape's dynamic shared memory (past the default 48 KiB
    /// where needed).
    pub fn load(module: &Arc<CudaModule>) -> color_eyre::Result<Self> {
        use cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
        let mut fns = Vec::with_capacity(SHAPES.len() * EPILOGUES.len());
        for shape in SHAPES {
            for epi in EPILOGUES {
                let name = format!("gemm_{}_{}", shape.name(), epi.name());
                let f = module.load_function(&name)?;
                f.set_attribute(
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    shape.smem_bytes() as i32,
                )
                .map_err(|e| eyre!("{name}: {} bytes of shared memory: {e}", shape.smem_bytes()))?;
                fns.push(f);
            }
        }
        Ok(Self { fns })
    }

    fn get(&self, shape: Shape, epi: Epilogue) -> &CudaFunction {
        let s = SHAPES.iter().position(|&x| x == shape).unwrap();
        &self.fns[s * EPILOGUES.len() + epi.index()]
    }
}

/// The widest GEMM output (wi: 2·intermediate): Julia-1's 2·1152, or GLiDE-0.4B's 2·2624.
#[cfg(not(feature = "glide"))]
const MAX_N: usize = 2304;
#[cfg(feature = "glide")]
const MAX_N: usize = 5248;

/// Split-K scratch: a BM × BN f32 partial tile per (tile, split), and an arrival counter per
/// tile (zero between launches: the last block of a tile resets it).
pub struct Scratch {
    pub(crate) ws: CudaSlice<f32>,
    pub(crate) counters: CudaSlice<u32>,
}

impl Scratch {
    /// Enough for any configuration with m ≤ `max_m` and n ≤ `MAX_N`.
    pub fn new(stream: &Arc<CudaStream>, max_m: usize) -> color_eyre::Result<Self> {
        // Over shapes, ⌈m/BM⌉·BM ≤ m + 255 rows of tiles; 4 splits.
        let rows = max_m + 255;
        Ok(Self {
            ws: stream.alloc_zeros(4 * rows * MAX_N)?,
            counters: stream.alloc_zeros((MAX_N / 64) * max_m.div_ceil(32))?,
        })
    }
}

/// LayerNorm inputs for the ln epilogues: the row statistics of `a` (Σ, Σ² per row, as a
/// `ResStats` GEMM writes them) and the folded weights' column sums.
pub struct LnInputs<'a, 'b> {
    pub stats: &'b CudaView<'a, f32>,
    pub colsum: &'b CudaView<'a, f32>,
    pub eps: f32,
}

/// One GEMM: `a` is `[m, k]`, `w` `[n, k]`, `c` `[m, n]` (`[m, n/2]` for `LnGeglu`). The row count
/// `m` is taken from the views' lengths, so buffers bigger than the request are passed as views
/// of their first `m` rows (likewise `zero`: the kernel clears all of its length).
pub struct Gemm<'a, 'b> {
    pub epi: Epilogue,
    pub a: &'b CudaView<'a, f16>,
    pub w: &'b CudaView<'a, f16>,
    pub k: usize,
    pub c: &'b mut CudaViewMut<'a, f16>,
    /// For the ln epilogues.
    pub ln: Option<LnInputs<'a, 'b>>,
    /// For `Rope` / `LnRope`: (cos, sin) per position (row) and pair, `[≥ m][32][2]`
    /// (`prep::rope_table`).
    pub rope: Option<&'b CudaView<'a, f32>>,
    /// For the bias epilogues: `n` values.
    pub bias: Option<&'b CudaView<'a, f32>>,
    /// For the resstats epilogues: `2m` floats, zero beforehand, that the row statistics are
    /// added to.
    pub stats_out: Option<&'b mut CudaViewMut<'a, f32>>,
    /// A buffer to clear on the way (the `stats_out` of a later `ResStats` GEMM).
    pub zero: Option<&'b mut CudaViewMut<'a, f32>>,
}

/// The raw device address of a buffer, for the kernels' pointer parameters (`res` aliases `c`,
/// which cudarc's typed arguments can't express).
pub(crate) fn ptr<T>(stream: &Arc<CudaStream>, x: &impl DevicePtr<T>) -> u64 {
    x.device_ptr(stream).0
}

/// Checks `g` against everything the kernel assumes, then launches it with `cfg`.
pub fn launch(
    stream: &Arc<CudaStream>,
    kernels: &GemmKernels,
    scratch: &Scratch,
    cfg: Config,
    g: Gemm,
) -> color_eyre::Result<()> {
    let k = g.k;
    ensure!(
        k > 0 && k.is_multiple_of(32),
        "gemm: k = {k} is not a multiple of 32"
    );
    ensure!(
        g.a.len().is_multiple_of(k) && g.w.len().is_multiple_of(k),
        "gemm: a or w is not whole rows of {k}"
    );
    let (m, n) = (g.a.len() / k, g.w.len() / k);
    ensure!(m > 0, "gemm: no rows");
    ensure!(
        n.is_multiple_of(64) && n <= MAX_N,
        "gemm: n = {n} is not a multiple of 64 up to {MAX_N}"
    );
    let n_out = if g.epi == Epilogue::LnGeglu { n / 2 } else { n };
    ensure!(
        g.c.len() == m * n_out,
        "gemm: c has {} elements, not {m} × {n_out}",
        g.c.len()
    );
    ensure!(
        (1..=4).contains(&cfg.splits) && cfg.splits as usize <= k / 32,
        "gemm: {} splits for {} K steps",
        cfg.splits,
        k / 32
    );
    let bn = cfg.shape.bn();
    ensure!(
        n.is_multiple_of(bn),
        "gemm: n = {n} is not a multiple of the {cfg} tile's {bn} columns"
    );
    let tiles = (n / bn) * m.div_ceil(cfg.shape.bm());
    ensure!(
        cfg.splits == 1
            || (tiles * cfg.splits as usize * cfg.shape.bm() * bn <= scratch.ws.len()
                && tiles <= scratch.counters.len()),
        "gemm: the split-K scratch is too small for m = {m}"
    );
    ensure!(
        g.ln.is_some() == g.epi.ln(),
        "gemm: LayerNorm inputs go with the ln epilogues"
    );
    if let Some(ln) = &g.ln {
        ensure!(
            ln.stats.len() >= 2 * m && ln.colsum.len() == n,
            "gemm: LayerNorm statistics or column sums have the wrong size"
        );
    }
    let needs_rope = matches!(g.epi, Epilogue::Rope | Epilogue::LnRope);
    ensure!(
        g.rope.is_some() == needs_rope,
        "gemm: a RoPE table goes with the rope epilogues"
    );
    if let Some(rope) = g.rope {
        ensure!(
            rope.len() >= m * 64 && n.is_multiple_of(3 * 64),
            "gemm: the RoPE table is too short for {m} positions, or n = {n} isn't qkv"
        );
    }
    ensure!(
        g.stats_out.is_some() == g.epi.res(),
        "gemm: output statistics go with the resstats epilogues"
    );
    ensure!(
        g.bias.is_some() == g.epi.bias() && g.bias.is_none_or(|b| b.len() == n),
        "gemm: a bias of n values goes with the bias epilogues"
    );
    if let Some(s) = &g.stats_out {
        ensure!(
            s.len() >= 2 * m,
            "gemm: the output statistics buffer is too small"
        );
    }

    let null = 0u64;
    let (a, w, c) = (ptr(stream, g.a), ptr(stream, g.w), ptr(stream, &*g.c));
    let res = if g.epi.res() { c } else { null };
    let (ws, counters) = (ptr(stream, &scratch.ws), ptr(stream, &scratch.counters));
    let (stats_in, colsum, eps) = match &g.ln {
        Some(ln) => (ptr(stream, ln.stats), ptr(stream, ln.colsum), ln.eps),
        None => (null, null, 0.0),
    };
    let stats_out = g.stats_out.as_deref().map_or(null, |s| ptr(stream, s));
    let rope = g.rope.map_or(null, |r| ptr(stream, r));
    let bias = g.bias.map_or(null, |b| ptr(stream, b));
    let (zero, zero_len) = g
        .zero
        .as_deref()
        .map_or((null, 0), |z| (ptr(stream, z), z.len() as u32));
    ensure!(
        zero == null || (zero != stats_in && zero != stats_out),
        "gemm: the buffer to clear is one this GEMM uses"
    );
    let (m32, n32, k32) = (m as u32, n as u32, k as u32);

    let cfg_launch = LaunchConfig {
        grid_dim: (
            (n / bn) as u32,
            m.div_ceil(cfg.shape.bm()) as u32,
            cfg.splits,
        ),
        block_dim: (cfg.shape.threads(), 1, 1),
        shared_mem_bytes: cfg.shape.smem_bytes() as u32,
    };
    let f = kernels.get(cfg.shape, g.epi);
    let mut launch = stream.launch_builder(f);
    // gemm_*(a, w, c, res, ws, counters, stats_in, colsum, stats_out, zero, zero_len, m, n, k,
    // eps, rope, bias): pointers are u64, the rest u32 / f32.
    launch
        .arg(&a)
        .arg(&w)
        .arg(&c)
        .arg(&res)
        .arg(&ws)
        .arg(&counters)
        .arg(&stats_in)
        .arg(&colsum)
        .arg(&stats_out)
        .arg(&zero)
        .arg(&zero_len)
        .arg(&m32)
        .arg(&n32)
        .arg(&k32)
        .arg(&eps)
        .arg(&rope)
        .arg(&bias);
    // SAFETY: the checks above are the kernel's requirements: the sizes of a, w, c, the LN
    // inputs, the RoPE table, the bias and the statistics, n % BN, k % 32, the scratch size for split-K, and a null pointer
    // only where the epilogue doesn't read it. The buffers are cudarc allocations or weight spans
    // (16-byte aligned, rows of k a multiple of 32 elements). res aliasing c is allowed; `zero`
    // is not read by this GEMM. The block size and dynamic shared memory match the kernel's
    // shape (`load` allowed that much).
    let name = || format!("gemm_{}_{}", cfg.shape.name(), g.epi.name());
    crate::flame::around(stream, name, || unsafe { launch.launch(cfg_launch) })
        .map_err(|e| eyre!("{} ({cfg}): {e}", name()))?;
    Ok(())
}
