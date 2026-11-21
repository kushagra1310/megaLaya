//! GLiDE-0.4B's head (the `glide` feature): the final LayerNorm on one row per request (the last
//! token before [SEP], the final "(" of "Answer: ("), then a 255-way linear readout; one `readout`
//! launch. It stands in for Julia-1's `forward::GpuHead` with the same interface, so `engine`
//! runs either: a request's single "marker" is its readout row, its question type is unused, and
//! each marker gives `LOGITS_PER_MARKER` logits instead of one.

use std::sync::Arc;

use color_eyre::eyre::ensure;
use cudarc::driver::{CudaSlice, CudaStream, CudaView, LaunchConfig, PushKernelArg};
use half::f16;

use crate::{
    D, gemm,
    weights::{GpuWeights, READOUT_ROWS},
};

/// Logits per marker: the readout's options.
pub const LOGITS_PER_MARKER: usize = crate::checkpoint::READOUT;
/// Values per marker in the logits buffer (`READOUT_ROWS`, of which the first
/// `LOGITS_PER_MARKER` are logits).
pub const LOGIT_STRIDE: usize = READOUT_ROWS;

/// Threads per block of the `readout` kernel (its `READOUT_BLOCK`).
const READOUT_BLOCK: u32 = 256;

/// The head's device buffers, kept between requests like `forward::EncoderBuffers`: the readout
/// rows (uploaded per request, `k` values) and the logits (`readout` writes `k · LOGIT_STRIDE`).
pub struct HeadBuffers {
    pub markers: CudaSlice<u32>,
    pub logits: CudaSlice<f32>,
}

impl HeadBuffers {
    /// Room for `max_markers` readout rows. `max_n` and `ff` are Julia's head's (unused).
    pub fn new(
        stream: &Arc<CudaStream>,
        _max_n: usize,
        _ff: usize,
        max_markers: usize,
    ) -> color_eyre::Result<Self> {
        let km = max_markers.max(1);
        Ok(Self {
            markers: stream.alloc_zeros(km)?,
            logits: stream.alloc_zeros(km * LOGIT_STRIDE)?,
        })
    }
}

pub struct GpuHead<'a> {
    pub stream: &'a Arc<CudaStream>,
    pub kernels: &'a crate::Kernels,
    pub w: &'a GpuWeights,
    /// The encoder's final norm eps.
    pub eps: f32,
    /// Rows (tokens) of the request or batch, and readout rows.
    n: usize,
    k: usize,
    markers: CudaSlice<u32>,
    logits: CudaSlice<f32>,
    /// Julia's `--head-full`; GLiDE's head has nothing to run on more rows (ignored).
    pub full: bool,
}

impl<'a> GpuHead<'a> {
    /// GLiDE's head has no feed-forward layer.
    pub fn ff(_w: &GpuWeights) -> usize {
        0
    }

    /// A head for `n` rows and `k` readout rows on `b`, whose `markers` starts with the `k` rows
    /// (the caller uploads them). The arguments are `forward::GpuHead::from_buffers`'.
    #[allow(clippy::too_many_arguments)]
    pub fn from_buffers(
        stream: &'a Arc<CudaStream>,
        kernels: &'a crate::Kernels,
        _scratch: &'a gemm::Scratch,
        w: &'a GpuWeights,
        eps: f32,
        _sms: usize,
        n: usize,
        k: usize,
        b: HeadBuffers,
    ) -> Self {
        Self {
            stream,
            kernels,
            w,
            eps,
            n,
            k,
            markers: b.markers,
            logits: b.logits,
            full: false,
        }
    }

    pub fn into_buffers(self) -> HeadBuffers {
        HeadBuffers {
            markers: self.markers,
            logits: self.logits,
        }
    }

    /// Per-request rows and readout rows of a batch. The readout rows were uploaded with the
    /// requests' offsets added (as `engine::launch_batch` does), so nothing else differs per
    /// request.
    pub fn set_batch(&mut self, lengths: &[usize], ks: &[usize]) -> color_eyre::Result<()> {
        ensure!(
            lengths.len() == ks.len()
                && lengths.iter().sum::<usize>() == self.n
                && ks.iter().sum::<usize>() == self.k,
            "head batch: requests of {lengths:?} rows and {ks:?} readout rows for {} rows and {}",
            self.n,
            self.k
        );
        Ok(())
    }

    /// Every readout row's `LOGIT_STRIDE` values (`engine::Pending` keeps the first
    /// `LOGITS_PER_MARKER` of each).
    pub fn logits_view(&self) -> CudaView<'_, f32> {
        self.logits.slice(..self.k * LOGIT_STRIDE)
    }

    /// Whether the megakernel could run this head inside (`EncoderPath::MegaHead`): not GLiDE's,
    /// which runs after the encoder.
    pub fn markers_only(&self) -> bool {
        false
    }

    /// The head's launches.
    pub fn launches(&self) -> usize {
        1
    }

    /// Queues the readout: the final norm of each readout row of `x_enc`, then its logits.
    pub fn launch_all(&mut self, x_enc: &CudaSlice<f16>, _qtype: usize) -> color_eyre::Result<()> {
        ensure!(self.k > 0, "a GLiDE request needs its readout row");
        ensure!(x_enc.len() >= self.n * D, "the stream has fewer than {} rows", self.n);
        let x = x_enc.slice(..self.n * D);
        let rows = self.markers.slice(..self.k);
        let w = self.w.f16.slice(self.w.layout.readout.range());
        let mut logits = self.logits.slice_mut(..self.k * LOGIT_STRIDE);
        let cfg = LaunchConfig {
            grid_dim: (self.k as u32, 1, 1),
            block_dim: (READOUT_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let (x_len, rows_len, w_len) = (x.len() as u64, rows.len() as u64, w.len() as u64);
        let mut launch = self.stream.launch_builder(&self.kernels.readout);
        // readout(x: &[f16], rows: &[u32], w: &[f16], eps: f32, logits: *mut f32)
        launch
            .arg(&x)
            .arg(&x_len)
            .arg(&rows)
            .arg(&rows_len)
            .arg(&w)
            .arg(&w_len)
            .arg(&self.eps)
            .arg(&mut logits);
        // SAFETY: x is n rows of D, rows k values each < n (the engine checks), w the
        // [READOUT_ROWS, D] readout (a 128-byte aligned span), logits k · READOUT_ROWS values;
        // one block of READOUT_BLOCK threads per row.
        let stream = self.stream;
        crate::flame::around(stream, || "readout".into(), || unsafe { launch.launch(cfg) })?;
        Ok(())
    }

    /// Queues a batch's readout (`set_batch`): the same launch, the rows already offset.
    pub fn launch_all_batch(
        &mut self,
        x_enc: &CudaSlice<f16>,
        _qtypes: &[usize],
    ) -> color_eyre::Result<()> {
        self.launch_all(x_enc, 0)
    }

    pub fn run(&mut self, x_enc: &CudaSlice<f16>, qtype: usize) -> color_eyre::Result<Vec<f32>> {
        self.launch_all(x_enc, qtype)?;
        Ok(self.stream.clone_dtoh(&self.logits_view())?)
    }
}
