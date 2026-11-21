//! A loaded model, for programs that embed julia-cuda: the kernels, the weights on the GPU and the
//! split-K scratch, answering requests on one stream. `launch` queues one request's forward pass
//! without waiting for it, so `Engine::run` queues a batch's requests back to back and waits once
//! (the CLI's `serve` runs them one at a time). With `Engine::batch_concat`, `launch_batch`
//! runs several requests as one forward pass instead, their rows concatenated into one stream.

use std::{
    path::Path,
    sync::{Arc, Mutex},
};

use color_eyre::eyre::ensure;
use cudarc::driver::{
    CudaContext, CudaEvent, CudaSlice, CudaStream,
    sys::{CUdevice_attribute, CUevent_flags},
};
use julia_rs::sequence::Sequence;
#[cfg(not(feature = "glide"))]
use julia_rs::sequence::{Request, sequence};

use crate::{
    D, Kernels,
    checkpoint::Checkpoint,
    embed_views,
    forward::{
        EncoderBuffers, GpuEncoder, GpuHead, HeadBuffers, MAX_BATCH, MAX_BATCH_MARKERS, MAX_MARKERS,
    },
    gemm, load_kernels,
    weights::{GpuWeights, HostWeights},
};

/// Logits per marker (Julia's 1, GLiDE's 255 options), and values per marker in a head's
/// logits buffer.
#[cfg(not(feature = "glide"))]
pub const LOGITS_PER_MARKER: usize = 1;
#[cfg(not(feature = "glide"))]
const LOGIT_STRIDE: usize = 1;
#[cfg(feature = "glide")]
pub use crate::readout::LOGITS_PER_MARKER;
#[cfg(feature = "glide")]
use crate::readout::LOGIT_STRIDE;

/// The most rows `Engine::set_batch_rows` takes: a set of buffers at 8192 rows is about 120 MB,
/// and the GEMM scratch about 300 MB.
pub const MAX_BATCH_ROWS: usize = 16384;

/// Requests `Engine::run` queues before it waits: each holds its buffers until it has run (about
/// 15 MB at 1024 tokens).
const QUEUE: usize = 16;

/// The device buffers of one request in flight: the token ids, and the encoder's and the head's
/// (each sized for the pool's rows, see `EncoderBuffers` for why none needs clearing).
struct RequestBuffers {
    ids: CudaSlice<u32>,
    enc: EncoderBuffers,
    head: HeadBuffers,
}

/// The buffers requests run on, allocated once and reused: one `RequestBuffers` per request in
/// flight (two requests queued together never share), taken by `launch` and given back by
/// `Pending::finish`. The pool grows when more requests are in flight than ever before (up to
/// `Engine::run`'s `QUEUE`, or one for `serve`) and keeps what it grew to. A request that fails or
/// is dropped without `finish` takes its buffers with it (they're freed, and the pool makes a new
/// set when it next runs dry), so a set that was in an unknown state is never reused.
pub struct Pool {
    stream: Arc<CudaStream>,
    /// Rows each set has room for.
    max_length: usize,
    inter: usize,
    ff: usize,
    free: Mutex<Vec<RequestBuffers>>,
}

impl Pool {
    /// A pool for requests of up to `max_length` tokens, with one set allocated. `inter` is the
    /// encoder's MLP size, `ff` the head's (`GpuHead::ff`).
    pub fn new(
        stream: &Arc<CudaStream>,
        max_length: usize,
        inter: usize,
        ff: usize,
    ) -> color_eyre::Result<Self> {
        let pool = Self {
            stream: stream.clone(),
            max_length,
            inter,
            ff,
            free: Mutex::new(vec![]),
        };
        let first = pool.make()?;
        pool.give(first);
        Ok(pool)
    }

    fn make(&self) -> color_eyre::Result<RequestBuffers> {
        let (s, n) = (&self.stream, self.max_length);
        Ok(RequestBuffers {
            ids: s.alloc_zeros(n)?,
            enc: EncoderBuffers::new(s, n, self.inter)?,
            head: HeadBuffers::new(s, n, self.ff, MAX_BATCH_MARKERS)?,
        })
    }

    fn take(&self) -> color_eyre::Result<RequestBuffers> {
        let free = self.free.lock().unwrap().pop();
        free.map_or_else(|| self.make(), Ok)
    }

    fn give(&self, b: RequestBuffers) {
        self.free.lock().unwrap().push(b);
    }
}

/// The model on GPU 0.
pub struct Engine {
    pub stream: Arc<CudaStream>,
    pub kernels: Kernels,
    pub gpu: GpuWeights,
    pub ck: Checkpoint,
    pub scratch: gemm::Scratch,
    /// The per-request buffers, reused.
    pub pool: Pool,
    pub sms: usize,
    pub max_length: usize,
    pub head_length: usize,
    /// The most rows a batch of concatenated requests has (`batch_concat`): `max_length` unless
    /// `set_batch_rows` raised it. The pool's buffers and the scratch are sized for it.
    pub batch_rows: usize,
    /// Run the head's last layer and the scorer on every row, not only the marker rows
    /// (`GpuHead::full`; the logits are the same, for comparison).
    pub head_full: bool,
    /// `run` concatenates consecutive requests into batches of up to `batch_rows` rows (and
    /// `MAX_BATCH` requests), one forward pass each (`launch_batch`), instead of one forward pass
    /// per request. Not with the megakernel.
    pub batch_concat: bool,
    /// With the megakernel: L2 prefetches of the next phase's weights before each grid barrier
    /// (`GpuEncoder::preload`).
    pub mega_preload: bool,
    /// The GPU's name.
    pub device: String,
    /// The fastest path per length, from `calibrate`; `EncoderPath::Auto` reads it.
    pub path_table: Option<PathTable>,
}

/// Token counts `calibrate` times (those over the engine's `max_length` are dropped).
pub const BUCKETS: [usize; 7] = [64, 128, 256, 384, 512, 768, 1024];

/// The fastest concrete path per length bucket, sorted by bucket.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PathTable {
    pub entries: Vec<(usize, EncoderPath)>,
}

impl PathTable {
    /// The path for `n` tokens: the nearest bucket at or above `n`, else the largest bucket.
    /// `PerStep` for an empty table.
    pub fn pick(&self, n: usize) -> EncoderPath {
        (self.entries.iter().find(|(b, _)| *b >= n))
            .or(self.entries.last())
            .map_or(EncoderPath::PerStep, |&(_, p)| p)
    }
}

/// How the encoder runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EncoderPath {
    /// Every step its own launch (`embed`, then five per layer).
    #[default]
    PerStep,
    /// `embed`, then each layer as one persistent launch (`layer`).
    LayerKernel,
    /// The embedding and every layer in one persistent launch (`model`).
    Mega,
    /// Per request, the fastest of the four for its length (`Engine::calibrate`'s table).
    /// Without a table, `PerStep`, the default.
    Auto,
    /// `Mega` with the head inside the same launch: one launch from the token ids to the logits
    /// (`GpuEncoder::launch_model_head`). With `head_full` or no markers the head stays
    /// launches, as `Mega`.
    MegaHead,
}

/// One request's forward pass (or one batch's), queued: its buffers (alive until it has run) and
/// its timing events.
pub struct Pending<'a> {
    pool: &'a Pool,
    /// Markers of each request (one, unless a batch), in the order of the logits.
    ks: Vec<usize>,
    ids: CudaSlice<u32>,
    enc: GpuEncoder<'a>,
    head: GpuHead<'a>,
    start: CudaEvent,
    end: CudaEvent,
}

impl Pending<'_> {
    /// Waits for the forward pass: the logits, and its GPU time in ms (embed to logits). A batch's
    /// logits are every request's, in order (`finish_batch` splits them).
    pub fn finish(self) -> color_eyre::Result<(Vec<f32>, f32)> {
        let (logits, ms) = self.finish_batch()?;
        Ok((logits.concat(), ms))
    }

    /// Waits for the forward pass: each request's logits, and the GPU time in ms of the whole.
    pub fn finish_batch(self) -> color_eyre::Result<(Vec<Vec<f32>>, f32)> {
        let all = self.head.stream.clone_dtoh(&self.head.logits_view())?;
        let ms = self.start.elapsed_ms(&self.end)?;
        // The forward pass has run (the copy above waited for it): its buffers are free again.
        self.pool.give(RequestBuffers {
            ids: self.ids,
            enc: self.enc.into_buffers(),
            head: self.head.into_buffers(),
        });
        ensure!(
            all.iter().all(|z| z.is_finite()),
            "inference returned nonfinite logits"
        );
        // Per marker: Julia's one logit; GLiDE's readout, `LOGIT_STRIDE` values of which the
        // first `LOGITS_PER_MARKER` are its options'.
        let mut rest = &all[..];
        let logits = (self.ks.iter())
            .map(|&k| {
                let (mine, more) = rest.split_at(k * LOGIT_STRIDE);
                rest = more;
                (mine.chunks_exact(LOGIT_STRIDE))
                    .flat_map(|m| &m[..LOGITS_PER_MARKER])
                    .copied()
                    .collect()
            })
            .collect();
        Ok((logits, ms))
    }
}

/// Queues `seq`'s forward pass (embed, the encoder, the head) on `stream`: 125 launches, 37
/// with the layer kernel, 15 with the megakernel (one fewer with `head_full`: no `gather_rows`),
/// 1 with the head inside it (`MegaHead`), on a set of buffers from `pool` (allocating nothing,
/// if one is free). `preload`: the megakernel's (`GpuEncoder::preload`).
#[allow(clippy::too_many_arguments)]
pub fn launch<'a>(
    stream: &'a Arc<CudaStream>,
    kernels: &'a Kernels,
    scratch: &'a gemm::Scratch,
    pool: &'a Pool,
    gpu: &'a GpuWeights,
    ck: &Checkpoint,
    sms: usize,
    seq: &Sequence,
    path: EncoderPath,
    head_full: bool,
    preload: bool,
) -> color_eyre::Result<Pending<'a>> {
    let c = &ck.config;
    let n = seq.ids.len();
    ensure!(
        seq.markers.iter().all(|&m| m < n),
        "a marker is past the sequence"
    );
    let markers: Vec<u32> = seq.markers.iter().map(|&m| m as u32).collect();
    ensure!(
        n <= pool.max_length,
        "a sequence of {n} tokens is over the buffers' {}",
        pool.max_length
    );
    ensure!(
        markers.len() <= MAX_MARKERS,
        "{} markers, at most {MAX_MARKERS}",
        markers.len()
    );
    // On error below, `bufs` is dropped, not given back.
    let mut bufs = pool.take()?;
    // Upload the ids and the markers into the buffers' first n / k values.
    stream.memcpy_htod(&seq.ids, &mut bufs.ids.slice_mut(..n))?;
    stream.memcpy_htod(&markers, &mut bufs.head.markers.slice_mut(..markers.len()))?;
    let mut enc = GpuEncoder::from_buffers(
        stream,
        kernels,
        scratch,
        gpu,
        c.norm_eps,
        c.local_window / 2,
        sms,
        n,
        c.intermediate,
        bufs.enc,
    );
    enc.fused = path == EncoderPath::LayerKernel;
    enc.mega = matches!(path, EncoderPath::Mega | EncoderPath::MegaHead);
    enc.preload = preload;
    let mut head = GpuHead::from_buffers(
        stream,
        kernels,
        scratch,
        gpu,
        c.norm_eps,
        sms,
        n,
        markers.len(),
        bufs.head,
    );
    head.full = head_full;
    let ids = bufs.ids;

    let ks = vec![markers.len()];
    let timing = Some(CUevent_flags::CU_EVENT_DEFAULT);
    let start = stream.record_event(timing)?;
    let n_layers = gpu.layout.layers.len();
    if path == EncoderPath::MegaHead && head.markers_only() {
        enc.launch_model_head(&ids, &head, seq.qtype as usize)?;
    } else if enc.mega {
        enc.launch_model(&ids, n_layers)?;
        head.launch_all(&enc.x, seq.qtype as usize)?;
    } else {
        embed_views(
            stream,
            kernels,
            gpu,
            &ids.slice(..n),
            c.norm_eps,
            &mut enc.x.slice_mut(..n * D),
        )?;
        for l in 0..n_layers {
            enc.launch_layer(l)?;
        }
        head.launch_all(&enc.x, seq.qtype as usize)?;
    }
    let end = stream.record_event(timing)?;
    Ok(Pending {
        pool,
        ks,
        ids,
        enc,
        head,
        start,
        end,
    })
}

/// Queues the forward pass of `seqs` as one batch: their rows concatenated into one stream of
/// Σn rows (no padding), every row-wise step (embed, the GEMMs, the LayerNorms) on all of them
/// at once, RoPE positions and attention's keys per request (`GpuEncoder::set_batch`), and the
/// head per request where it differs (question type, attention, markers: `GpuHead::set_batch`).
/// The rows have to fit in one set of `pool`'s buffers (Σn <= its `max_length`), at most
/// `MAX_BATCH` requests of at most `MAX_MARKERS` markers each. `Pending::finish_batch` gives
/// each request's logits. Per-step kernels, the layer kernel or the megakernel (`preload`: its
/// L2 preload); not the head inside the megakernel (`MegaHead`), whose head is per request.
#[allow(clippy::too_many_arguments)]
pub fn launch_batch<'a>(
    stream: &'a Arc<CudaStream>,
    kernels: &'a Kernels,
    scratch: &'a gemm::Scratch,
    pool: &'a Pool,
    gpu: &'a GpuWeights,
    ck: &Checkpoint,
    sms: usize,
    seqs: &[Sequence],
    path: EncoderPath,
    head_full: bool,
    preload: bool,
) -> color_eyre::Result<Pending<'a>> {
    let c = &ck.config;
    ensure!(
        path != EncoderPath::MegaHead,
        "batches of concatenated requests don't run the head inside the megakernel"
    );
    ensure!(
        !seqs.is_empty() && seqs.len() <= MAX_BATCH,
        "a batch of {} requests, 1 to {MAX_BATCH}",
        seqs.len()
    );
    let lengths: Vec<usize> = seqs.iter().map(|s| s.ids.len()).collect();
    let ks: Vec<usize> = seqs.iter().map(|s| s.markers.len()).collect();
    let n: usize = lengths.iter().sum();
    ensure!(
        n <= pool.max_length,
        "a batch of {n} tokens is over the buffers' {}",
        pool.max_length
    );
    let (mut ids, mut markers) = (Vec::with_capacity(n), vec![]);
    for s in seqs {
        let (start, len) = (ids.len(), s.ids.len());
        ensure!(len > 0, "a request without tokens");
        ensure!(
            s.markers.iter().all(|&m| m < len),
            "a marker is past the sequence"
        );
        ensure!(
            s.markers.len() <= MAX_MARKERS,
            "{} markers, at most {MAX_MARKERS}",
            s.markers.len()
        );
        ids.extend_from_slice(&s.ids);
        markers.extend(s.markers.iter().map(|&m| (start + m) as u32));
    }
    let k = markers.len();
    let mut bufs = pool.take()?;
    stream.memcpy_htod(&ids, &mut bufs.ids.slice_mut(..n))?;
    if k > 0 {
        stream.memcpy_htod(&markers, &mut bufs.head.markers.slice_mut(..k))?;
    }
    let mut enc = GpuEncoder::from_buffers(
        stream,
        kernels,
        scratch,
        gpu,
        c.norm_eps,
        c.local_window / 2,
        sms,
        n,
        c.intermediate,
        bufs.enc,
    );
    enc.fused = path == EncoderPath::LayerKernel;
    enc.mega = path == EncoderPath::Mega;
    enc.preload = preload;
    let mut head = GpuHead::from_buffers(
        stream, kernels, scratch, gpu, c.norm_eps, sms, n, k, bufs.head,
    );
    head.full = head_full;
    let ids_dev = bufs.ids;
    // The bounds and RoPE tables go in before the start event: set-up, as the uploads above.
    enc.set_batch(&lengths)?;
    head.set_batch(&lengths, &ks)?;

    let timing = Some(CUevent_flags::CU_EVENT_DEFAULT);
    let start = stream.record_event(timing)?;
    if enc.mega {
        enc.launch_model(&ids_dev, gpu.layout.layers.len())?;
    } else {
        embed_views(
            stream,
            kernels,
            gpu,
            &ids_dev.slice(..n),
            c.norm_eps,
            &mut enc.x.slice_mut(..n * D),
        )?;
        for l in 0..gpu.layout.layers.len() {
            enc.launch_layer(l)?;
        }
    }
    let qtypes: Vec<usize> = seqs.iter().map(|s| s.qtype as usize).collect();
    head.launch_all_batch(&enc.x, &qtypes)?;
    let end = stream.record_event(timing)?;
    Ok(Pending {
        pool,
        ks,
        ids: ids_dev,
        enc,
        head,
        start,
        end,
    })
}

/// `seqs` cut into consecutive batches for `launch_batch`: as many requests as fit in
/// `max_rows` rows, up to `MAX_BATCH` (a request alone is a batch of one).
pub fn batches(seqs: &[Sequence], max_rows: usize) -> Vec<&[Sequence]> {
    let mut out = vec![];
    let (mut start, mut rows) = (0, 0);
    for (i, s) in seqs.iter().enumerate() {
        let n = s.ids.len();
        if i > start && (rows + n > max_rows || i - start == MAX_BATCH) {
            out.push(&seqs[start..i]);
            (start, rows) = (i, 0);
        }
        rows += n;
    }
    if start < seqs.len() {
        out.push(&seqs[start..]);
    }
    out
}

impl Engine {
    /// Whether this machine can run it: the CUDA driver library loads and sees a GPU.
    pub fn available() -> bool {
        // SAFETY: only tries to load the library (no CUDA call before it's known to be there).
        let present = unsafe { cudarc::driver::sys::is_culib_present() };
        present && CudaContext::device_count().is_ok_and(|n| n > 0)
    }

    /// Opens the checkpoint in `dir` and uploads it to GPU 0. `max_length` defaults to the
    /// model's maximum; the requests' tokenization takes both lengths, as julia-rs's.
    pub fn load(
        dir: &Path,
        max_length: Option<usize>,
        head_length: usize,
    ) -> color_eyre::Result<Self> {
        let ctx = CudaContext::new(0)?;
        let kernels = load_kernels(&ctx)?;
        let ck = Checkpoint::open(dir)?;
        let c = &ck.config;
        ensure!(
            c.hidden == D,
            "the kernels are built for hidden size {D}, the model's is {}",
            c.hidden
        );
        let max_length = max_length.unwrap_or(c.max_positions);
        ensure!(
            max_length <= c.max_positions,
            "max_length {max_length} is over the model's {}",
            c.max_positions
        );
        let host = HostWeights::prepare(&ck);
        let stream = ctx.default_stream();
        let gpu = GpuWeights::upload(&stream, &host)?;
        let scratch = gemm::Scratch::new(&stream, max_length)?;
        let pool = Pool::new(&stream, max_length, c.intermediate, GpuHead::ff(&gpu))?;
        stream.synchronize()?;
        let sms = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        Ok(Self {
            stream,
            kernels,
            gpu,
            ck,
            scratch,
            pool,
            sms: sms as usize,
            max_length,
            head_length,
            batch_rows: max_length,
            head_full: false,
            batch_concat: false,
            mega_preload: false,
            device: ctx.name()?,
            path_table: None,
        })
    }

    /// Lets batches (`batch_concat`) grow to `rows` rows (at least `max_length`; at most
    /// `MAX_BATCH_ROWS`): reallocates the scratch and the pool's buffers for that many rows (the
    /// pool starts again from one set). Call it between runs, not with requests in flight.
    pub fn set_batch_rows(&mut self, rows: usize) -> color_eyre::Result<()> {
        let rows = rows.max(self.max_length);
        ensure!(
            rows <= MAX_BATCH_ROWS,
            "{rows} batch rows, at most {MAX_BATCH_ROWS}"
        );
        if rows == self.pool.max_length {
            self.batch_rows = rows;
            return Ok(());
        }
        // The old buffers go first, so both sets are never allocated at once.
        self.stream.synchronize()?;
        self.pool.free.lock().unwrap().clear();
        self.scratch = gemm::Scratch::new(&self.stream, rows)?;
        self.pool = Pool::new(&self.stream, rows, self.ck.config.intermediate, self.pool.ff)?;
        self.batch_rows = rows;
        Ok(())
    }

    /// `req` tokenized for the model (on the CPU; any thread). GLiDE's requests come tokenized.
    #[cfg(not(feature = "glide"))]
    pub fn sequence(&self, req: &Request) -> color_eyre::Result<Sequence> {
        sequence(&self.ck.tokenizer, req, self.max_length, self.head_length)
    }

    /// Runs `seqs` (each from `sequence`) in order: per request, the logits and the GPU time in
    /// ms. Up to `QUEUE` requests are queued before waiting, so the GPU doesn't idle between them.
    /// With `batch_concat`, consecutive requests run as batches (`batches`, `launch_batch`; a
    /// batch of one as `launch`), up to `QUEUE` batches queued before waiting, and each request's
    /// GPU time is its batch's divided by the batch's requests.
    pub fn run(
        &self,
        seqs: &[Sequence],
        path: EncoderPath,
    ) -> color_eyre::Result<Vec<(Vec<f32>, f32)>> {
        let mut out = Vec::with_capacity(seqs.len());
        if self.batch_concat {
            let groups = batches(seqs, self.batch_rows);
            for chunk in groups.chunks(QUEUE) {
                let pending = (chunk.iter())
                    .map(|group| {
                        let (s, k, sc, pool, gpu, ck) = (
                            &self.stream,
                            &self.kernels,
                            &self.scratch,
                            &self.pool,
                            &self.gpu,
                            &self.ck,
                        );
                        let path = self.resolve_batch(path, group);
                        // A batch of one runs as without batching.
                        match group {
                            [seq] => {
                                launch(
                                    s, k, sc, pool, gpu, ck, self.sms, seq, path, self.head_full,
                                    self.mega_preload,
                                )
                            }
                            _ => launch_batch(
                                s,
                                k,
                                sc,
                                pool,
                                gpu,
                                ck,
                                self.sms,
                                group,
                                path,
                                self.head_full,
                                self.mega_preload,
                            ),
                        }
                    })
                    .collect::<color_eyre::Result<Vec<_>>>()?;
                for p in pending {
                    let (logits, ms) = p.finish_batch()?;
                    let each = ms / logits.len() as f32;
                    out.extend(logits.into_iter().map(|l| (l, each)));
                }
            }
            return Ok(out);
        }
        let path_of = |seq: &Sequence| self.resolve(path, seq.ids.len());
        for chunk in seqs.chunks(QUEUE) {
            let pending = (chunk.iter())
                .map(|seq| {
                    launch(
                        &self.stream,
                        &self.kernels,
                        &self.scratch,
                        &self.pool,
                        &self.gpu,
                        &self.ck,
                        self.sms,
                        seq,
                        path_of(seq),
                        self.head_full,
                        self.mega_preload,
                    )
                })
                .collect::<color_eyre::Result<Vec<_>>>()?;
            for p in pending {
                out.push(p.finish()?);
            }
        }
        Ok(out)
    }

    /// `path` for a request of `n` tokens: `Auto` becomes the table's pick (`PerStep` without
    /// one); the others are as they are.
    pub fn resolve(&self, path: EncoderPath, n: usize) -> EncoderPath {
        match path {
            EncoderPath::Auto => self
                .path_table
                .as_ref()
                .map_or(EncoderPath::PerStep, |t| t.pick(n)),
            p => p,
        }
    }

    /// `path` for a batch (`group`, concatenated): `Auto` by its total rows; the head inside the
    /// megakernel is per request, so batches of several requests run the megakernel and then
    /// the head's own launches instead (`Mega`).
    pub fn resolve_batch(&self, path: EncoderPath, group: &[Sequence]) -> EncoderPath {
        let rows = group.iter().map(|q| q.ids.len()).sum();
        match (self.resolve(path, rows), group.len()) {
            (EncoderPath::MegaHead, 2..) => EncoderPath::Mega,
            (p, _) => p,
        }
    }

    /// Times each concrete path on synthetic requests of each bucket length (after a warm-up
    /// that lifts the clocks) and records the fastest per bucket in `path_table`. Returns the
    /// table with every path's best GPU time in ms, for printing.
    pub fn calibrate(&mut self) -> color_eyre::Result<Vec<(usize, [f32; 4])>> {
        const PATHS: [EncoderPath; 4] = [
            EncoderPath::PerStep,
            EncoderPath::LayerKernel,
            EncoderPath::Mega,
            EncoderPath::MegaHead,
        ];
        let vocab = self.ck.config.vocab as u32;
        let (mut entries, mut times) = (vec![], vec![]);
        for n in BUCKETS.into_iter().filter(|&n| n <= self.max_length) {
            let seq = Sequence {
                ids: (0..n as u32)
                    .map(|i| 10 + i % (vocab - 10).min(1000))
                    .collect(),
                markers: (0..4).map(|i| 8 + i * (n - 16) / 3).collect(),
                qtype: julia_rs::head::QType::Choice,
                truncated: false,
            };
            let mut ms = [0f32; 4];
            for (slot, path) in ms.iter_mut().zip(PATHS) {
                let run = || {
                    launch(
                        &self.stream,
                        &self.kernels,
                        &self.scratch,
                        &self.pool,
                        &self.gpu,
                        &self.ck,
                        self.sms,
                        &seq,
                        path,
                        self.head_full,
                        self.mega_preload,
                    )?
                    .finish()
                };
                crate::timing::warm_up(
                    &self.stream,
                    std::time::Duration::from_millis(300),
                    || run().map(drop),
                )?;
                let mut best = f32::INFINITY;
                for _ in 0..20 {
                    best = best.min(run()?.1);
                }
                *slot = best;
            }
            let fastest = (0..4).min_by(|&a, &b| ms[a].total_cmp(&ms[b])).unwrap();
            entries.push((n, PATHS[fastest]));
            times.push((n, ms));
        }
        self.path_table = Some(PathTable { entries });
        Ok(times)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use EncoderPath::{LayerKernel, Mega, PerStep};

    #[test]
    fn bucket_lookup() {
        let t = PathTable {
            entries: vec![(64, PerStep), (128, LayerKernel), (256, Mega)],
        };
        assert_eq!(t.pick(1), PerStep);
        assert_eq!(t.pick(64), PerStep);
        assert_eq!(t.pick(65), LayerKernel);
        assert_eq!(t.pick(256), Mega);
        assert_eq!(t.pick(900), Mega);
        assert_eq!(PathTable::default().pick(100), PerStep);
    }

    use julia_rs::head::QType;

    use crate::forward::batch_bounds;

    fn seq(n: usize) -> Sequence {
        Sequence {
            ids: vec![0; n],
            markers: vec![0],
            qtype: QType::Choice,
            truncated: false,
        }
    }

    /// Consecutive requests while their rows fit, at most `MAX_BATCH`; one too long for any
    /// batch is a batch of its own (and `launch` refuses it).
    #[test]
    fn batches_cut_at_the_row_and_request_caps() {
        let seqs: Vec<Sequence> = [300, 300, 500, 200, 1500, 10].map(seq).into();
        let lens = |b: &[Sequence]| b.iter().map(|s| s.ids.len()).collect::<Vec<_>>();
        let got: Vec<_> = batches(&seqs, 1024).into_iter().map(lens).collect();
        assert_eq!(
            got,
            [vec![300, 300], vec![500, 200], vec![1500], vec![10]]
        );
        let many: Vec<Sequence> = (0..MAX_BATCH + 3).map(|_| seq(4)).collect();
        let got: Vec<_> = batches(&many, 1024).iter().map(|b| b.len()).collect();
        assert_eq!(got, [MAX_BATCH, 3]);
    }

    #[test]
    fn bounds_are_each_rows_request() {
        assert_eq!(batch_bounds(&[2, 1, 3]), [0, 2, 0, 2, 2, 3, 3, 6, 3, 6, 3, 6]);
    }
}
