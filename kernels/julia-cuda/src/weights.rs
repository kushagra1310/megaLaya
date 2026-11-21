//! The model's weights as the kernels read them. Every matrix (and the embedding table) is f16 in
//! one buffer, every vector (LayerNorm weights, biases, column sums, type embeddings) f32 in
//! another; each tensor is a [`Span`] into one of the two. Prepared on the host once at load
//! ([`HostWeights::prepare`]), then uploaded with two copies ([`GpuWeights::upload`]).

use std::{marker::PhantomData, ops::Range, sync::Arc};

use color_eyre::eyre::ensure;
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use half::{f16, slice::HalfFloatSliceExt};

#[cfg(not(feature = "glide"))]
use crate::prep::fold_layernorm_bias;
use crate::{
    checkpoint::Checkpoint,
    prep::{fold_layernorm, interleave_geglu, permute_rope, rope_table},
};

/// Every span starts at a multiple of this many bytes: 16-byte vector loads and `ldmatrix` need
/// 16, and 128 is a whole cache line.
pub const ALIGN_BYTES: usize = 128;

/// Where a tensor is in the buffer of `T`s.
#[derive(Debug)]
pub struct Span<T> {
    pub start: usize,
    pub len: usize,
    _buffer: PhantomData<T>,
}

// Not derived: the derives would require `T: Clone`/`T: Copy`.
impl<T> Clone for Span<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Span<T> {}

impl<T> Span<T> {
    pub fn range(&self) -> Range<usize> {
        self.start..self.start + self.len
    }
}

/// One encoder layer's weights, matrices `[out, in]` as in the checkpoint.
#[derive(Clone, Debug)]
pub struct EncoderLayer {
    /// The attention LayerNorm's γ is folded in, except in layer 0, which has none; q and k rows
    /// permuted for RoPE (`prep::permute_rope`).
    pub wqkv: Span<f16>,
    /// `colsum` for the folded `wqkv`, in the same order; `None` in layer 0, which has no
    /// LayerNorm to fold.
    pub qkv_colsum: Option<Span<f32>>,
    pub wo: Span<f16>,
    /// The MLP LayerNorm's γ folded in, rows interleaved for GeGLU (`prep::interleave_geglu`).
    pub wi: Span<f16>,
    /// `colsum` for the folded `wi`, in the same interleaved order.
    pub wi_colsum: Span<f32>,
    pub wo_mlp: Span<f16>,
    /// Global attention (else sliding window).
    pub global: bool,
}

/// One head `nn.TransformerEncoderLayer` (pre-LayerNorm). Its LayerNorms (with biases) are folded
/// into in_proj and linear1 (`prep::fold_layernorm_bias`): γ into the weights, β into the biases.
#[derive(Clone, Debug)]
pub struct HeadLayer {
    /// `[3·D, D]`, q, k and v (no RoPE in the head), norm1 folded in.
    pub in_proj: Span<f16>,
    pub in_proj_colsum: Span<f32>,
    pub in_proj_b: Span<f32>,
    pub out_proj: Span<f16>,
    pub out_proj_b: Span<f32>,
    /// `[head_ff, D]`, norm2 folded in.
    pub linear1: Span<f16>,
    pub linear1_colsum: Span<f32>,
    pub linear1_b: Span<f32>,
    pub linear2: Span<f16>,
    pub linear2_b: Span<f32>,
}

/// LayerNorm (folded into lin1), lin1, GELU, lin2 (`[1, D]`).
#[derive(Clone, Debug)]
pub struct Scorer {
    pub lin1: Span<f16>,
    pub lin1_colsum: Span<f32>,
    pub lin1_b: Span<f32>,
    pub lin2: Span<f16>,
    /// lin2's single bias.
    pub lin2_b: f32,
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub tok_embeddings: Span<f16>,
    pub emb_norm: Span<f32>,
    /// RoPE (cos, sin) tables for the global and the sliding-window layers
    /// (`prep::rope_table`, up to `max_positions`).
    pub rope_global: Span<f32>,
    pub rope_local: Span<f32>,
    pub layers: Vec<EncoderLayer>,
    pub final_norm: Span<f32>,
    /// `[N_QTYPES, D]`, added to every row of the head's input.
    #[cfg(not(feature = "glide"))]
    pub type_emb: Span<f32>,
    #[cfg(not(feature = "glide"))]
    pub head: Vec<HeadLayer>,
    #[cfg(not(feature = "glide"))]
    pub scorer: Scorer,
    /// GLiDE's readout, `[READOUT_ROWS, D]`: the checkpoint's `[255, D]` with the final norm's γ
    /// folded in (so the readout reads the normalized row without γ), then a row of zeros.
    #[cfg(feature = "glide")]
    pub readout: Span<f16>,
}

/// Rows of `Layout::readout`: GLiDE's 255 options, padded to a multiple of 32 (a warp's rows).
#[cfg(feature = "glide")]
pub const READOUT_ROWS: usize = 256;

/// What the residual stream is scaled by, folded into the weights that write it (the embedding
/// norm's γ, Wo and Wo_mlp) and undone in the one GEMM that reads it without a LayerNorm (layer
/// 0's Wqkv); every other reader is a LayerNorm, which doesn't see the scale (up to its eps).
/// GLiDE's stream reaches 41056 on one channel, 63% of f16's 65504; scaled by 1/4 it stays under
/// 10.3k, with the same answers (megaLaya's `checks/glide_check.py`). Julia-1's: 1.
#[cfg(feature = "glide")]
pub const STREAM_SCALE: f32 = 0.25;
#[cfg(not(feature = "glide"))]
pub const STREAM_SCALE: f32 = 1.0;

fn scaled(v: &[f32], s: f32) -> Vec<f32> {
    v.iter().map(|&x| x * s).collect()
}

/// A growing buffer that hands out aligned spans.
struct Arena<T> {
    data: Vec<T>,
}

impl<T: Copy + Default> Arena<T> {
    /// Appends `len` elements, written by `fill`.
    fn push_with(&mut self, len: usize, fill: impl FnOnce(&mut [T])) -> Span<T> {
        let start = (self.data.len()).next_multiple_of(ALIGN_BYTES / size_of::<T>());
        self.data.resize(start + len, T::default());
        fill(&mut self.data[start..]);
        Span {
            start,
            len,
            _buffer: PhantomData,
        }
    }

    fn push(&mut self, src: &[T]) -> Span<T> {
        self.push_with(src.len(), |dst| dst.copy_from_slice(src))
    }
}

impl Arena<f16> {
    fn push_f32(&mut self, src: &[f32]) -> Span<f16> {
        self.push_with(src.len(), |dst| dst.convert_from_f32_slice(src))
    }
}

pub struct HostWeights {
    pub layout: Layout,
    pub f16: Vec<f16>,
    pub f32: Vec<f32>,
}

impl HostWeights {
    pub fn prepare(ck: &Checkpoint) -> Self {
        let (mut h, mut f) = (Arena { data: vec![] }, Arena { data: vec![] });
        let enc = ck.encoder();
        let s = STREAM_SCALE;
        let tok_embeddings = h.push_f32(ck.f32(&enc.tok_embeddings));
        let emb_norm = f.push(&scaled(ck.f32(&enc.emb_norm), s));
        let c = &ck.config;
        let rope_global = f.push(&rope_table(c.rope_theta_global, c.max_positions));
        let rope_local = f.push(&rope_table(c.rope_theta_local, c.max_positions));
        let layers = (enc.layers.iter())
            .map(|l| {
                // Folded (from layer 1), then q and k rows permuted for the RoPE epilogue.
                let wqkv = ck.f32(&l.wqkv);
                let k = ck.config.hidden;
                let (wqkv, qkv_colsum) = match &l.attn_norm {
                    Some(gamma) => {
                        let folded = fold_layernorm(wqkv, ck.f32(gamma));
                        let colsum = permute_rope(&folded.colsum, 1);
                        (h.push(&permute_rope(&folded.w, k)), Some(f.push(&colsum)))
                    }
                    // Layer 0 reads the stream without a LayerNorm: undo its scale.
                    None => (h.push_f32(&permute_rope(&scaled(wqkv, 1.0 / s), k)), None),
                };
                // Folded, then its rows (and their column sums) interleaved for the GEMM's
                // GeGLU epilogue.
                let wi = fold_layernorm(ck.f32(&l.wi), ck.f32(&l.mlp_norm));
                EncoderLayer {
                    wqkv,
                    qkv_colsum,
                    wo: h.push_f32(&scaled(ck.f32(&l.wo), s)),
                    wi: h.push(&interleave_geglu(&wi.w, k)),
                    wi_colsum: f.push(&interleave_geglu(&wi.colsum, 1)),
                    wo_mlp: h.push_f32(&scaled(ck.f32(&l.wo_mlp), s)),
                    global: l.global,
                }
            })
            .collect();
        let final_norm = f.push(ck.f32(&enc.final_norm));
        #[cfg(not(feature = "glide"))]
        let (type_emb, head, scorer) = {
            let t = &ck.tensors;
            let type_emb = f.push(ck.f32(&t.type_emb));
            let head = (t.head.iter())
                .map(|l| {
                    let (inp, inp_b) = fold_layernorm_bias(
                        ck.f32(&l.in_proj_w),
                        ck.f32(&l.norm1_w),
                        ck.f32(&l.norm1_b),
                        ck.f32(&l.in_proj_b),
                    );
                    let (lin1, lin1_b) = fold_layernorm_bias(
                        ck.f32(&l.linear1_w),
                        ck.f32(&l.norm2_w),
                        ck.f32(&l.norm2_b),
                        ck.f32(&l.linear1_b),
                    );
                    HeadLayer {
                        in_proj: h.push(&inp.w),
                        in_proj_colsum: f.push(&inp.colsum),
                        in_proj_b: f.push(&inp_b),
                        out_proj: h.push_f32(ck.f32(&l.out_proj_w)),
                        out_proj_b: f.push(ck.f32(&l.out_proj_b)),
                        linear1: h.push(&lin1.w),
                        linear1_colsum: f.push(&lin1.colsum),
                        linear1_b: f.push(&lin1_b),
                        linear2: h.push_f32(ck.f32(&l.linear2_w)),
                        linear2_b: f.push(ck.f32(&l.linear2_b)),
                    }
                })
                .collect();
            let s = &t.scorer;
            let (lin1, lin1_b) = fold_layernorm_bias(
                ck.f32(&s.lin1_w),
                ck.f32(&s.norm_w),
                ck.f32(&s.norm_b),
                ck.f32(&s.lin1_b),
            );
            let scorer = Scorer {
                lin1: h.push(&lin1.w),
                lin1_colsum: f.push(&lin1.colsum),
                lin1_b: f.push(&lin1_b),
                lin2: h.push_f32(ck.f32(&s.lin2_w)),
                lin2_b: ck.f32(&s.lin2_b)[0],
            };
            (type_emb, head, scorer)
        };
        #[cfg(feature = "glide")]
        let readout = {
            let (d, gamma) = (ck.config.hidden, ck.f32(&enc.final_norm));
            let r = ck.f32(&ck.readout);
            let mut w = vec![0f32; READOUT_ROWS * d];
            for (row, src) in w.chunks_exact_mut(d).zip(r.chunks_exact(d)) {
                for ((o, &x), &g) in row.iter_mut().zip(src).zip(gamma) {
                    *o = x * g;
                }
            }
            h.push_f32(&w)
        };
        Self {
            layout: Layout {
                tok_embeddings,
                emb_norm,
                rope_global,
                rope_local,
                layers,
                final_norm,
                #[cfg(not(feature = "glide"))]
                type_emb,
                #[cfg(not(feature = "glide"))]
                head,
                #[cfg(not(feature = "glide"))]
                scorer,
                #[cfg(feature = "glide")]
                readout,
            },
            f16: h.data,
            f32: f.data,
        }
    }
}

/// u64 words per encoder layer in `GpuWeights::layer_table` (the `model` kernel's `LAYER_WORDS`).
pub const LAYER_WORDS: usize = 8;

/// u64 words per head layer in `GpuWeights::head_table` (the `model` kernel's `HEAD_WORDS`).
pub const HEAD_WORDS: usize = 10;

/// Words after the head layers' in `GpuWeights::head_table`.
pub const HEAD_TAIL_WORDS: usize = 7;

pub struct GpuWeights {
    pub layout: Layout,
    pub f16: CudaSlice<f16>,
    pub f32: CudaSlice<f32>,
    /// The `model` kernel's per-layer descriptors, `LAYER_WORDS` u64 per encoder layer: the
    /// device addresses of wqkv, qkv_colsum (0 in layer 0, which has none), the layer's RoPE
    /// table, wo, wi, wi_colsum and wo_mlp, then 1 for a global layer, 0 for a sliding-window
    /// one.
    pub layer_table: CudaSlice<u64>,
    /// The megakernel's head descriptors, `HEAD_WORDS` u64 per head layer: the device addresses
    /// of in_proj, in_proj_colsum, in_proj_b, out_proj, out_proj_b, linear1, linear1_colsum,
    /// linear1_b, linear2 and linear2_b; then `HEAD_TAIL_WORDS`: the final norm's γ, the type
    /// embeddings, the scorer's lin1, lin1_colsum, lin1_b and lin2, and lin2's bias (its f32
    /// bits).
    #[cfg(not(feature = "glide"))]
    pub head_table: CudaSlice<u64>,
}

impl GpuWeights {
    pub fn upload(stream: &Arc<CudaStream>, host: &HostWeights) -> color_eyre::Result<Self> {
        let f16 = stream.clone_htod(&host.f16)?;
        let f32 = stream.clone_htod(&host.f32)?;
        // The buffers stay where they are for as long as `Self` does, so their addresses do.
        let (base16, base32) = (f16.device_ptr(stream).0, f32.device_ptr(stream).0);
        let at16 = |s: Span<f16>| base16 + (s.start * size_of::<f16>()) as u64;
        let at32 = |s: Span<f32>| base32 + (s.start * size_of::<f32>()) as u64;
        let l = &host.layout;
        let table: Vec<u64> = (l.layers.iter())
            .flat_map(|lay| {
                let rope = if lay.global {
                    l.rope_global
                } else {
                    l.rope_local
                };
                let words: [u64; LAYER_WORDS] = [
                    at16(lay.wqkv),
                    lay.qkv_colsum.map_or(0, at32),
                    at32(rope),
                    at16(lay.wo),
                    at16(lay.wi),
                    at32(lay.wi_colsum),
                    at16(lay.wo_mlp),
                    u64::from(lay.global),
                ];
                words
            })
            .collect();
        #[cfg(not(feature = "glide"))]
        let head: Vec<u64> = {
            let sc = &l.scorer;
            (l.head.iter())
                .flat_map(|h| {
                    let words: [u64; HEAD_WORDS] = [
                        at16(h.in_proj),
                        at32(h.in_proj_colsum),
                        at32(h.in_proj_b),
                        at16(h.out_proj),
                        at32(h.out_proj_b),
                        at16(h.linear1),
                        at32(h.linear1_colsum),
                        at32(h.linear1_b),
                        at16(h.linear2),
                        at32(h.linear2_b),
                    ];
                    words
                })
                .chain([
                    at32(l.final_norm),
                    at32(l.type_emb),
                    at16(sc.lin1),
                    at32(sc.lin1_colsum),
                    at32(sc.lin1_b),
                    at16(sc.lin2),
                    u64::from(sc.lin2_b.to_bits()),
                ])
                .collect()
        };
        Ok(Self {
            layout: host.layout.clone(),
            layer_table: stream.clone_htod(&table)?,
            #[cfg(not(feature = "glide"))]
            head_table: stream.clone_htod(&head)?,
            f16,
            f32,
        })
    }

    /// Downloads both buffers and checks them bit for bit against `host`.
    pub fn verify(&self, stream: &Arc<CudaStream>, host: &HostWeights) -> color_eyre::Result<()> {
        let f16 = stream.clone_dtoh(&self.f16)?;
        let f32 = stream.clone_dtoh(&self.f32)?;
        let bits16 = |v: &[f16]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let bits32 = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        ensure!(
            bits16(&f16) == bits16(&host.f16),
            "the f16 weights differ after the upload"
        );
        ensure!(
            bits32(&f32) == bits32(&host.f32),
            "the f32 weights differ after the upload"
        );
        Ok(())
    }
}

#[cfg(all(test, not(feature = "glide")))]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;

    /// The checkpoint, from `JULIA_MODEL` or ./model; `None` (test skipped) if it isn't there.
    fn checkpoint() -> Option<Checkpoint> {
        let dir = std::env::var_os("JULIA_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("model"));
        if !dir.join("model.safetensors").exists() {
            eprintln!(
                "skipped: no checkpoint at {} (set JULIA_MODEL)",
                dir.display()
            );
            return None;
        }
        Some(Checkpoint::open(&dir).unwrap())
    }

    fn f16_of(v: &[f32]) -> Vec<u16> {
        v.iter().map(|&x| f16::from_f32(x).to_bits()).collect()
    }

    /// Spot checks that each kind of tensor lands where its span says, aligned, with the right
    /// contents: converted, folded, or copied.
    #[test]
    fn prepared_weights_match_the_checkpoint() {
        let Some(ck) = checkpoint() else { return };
        let w = HostWeights::prepare(&ck);
        let (t, l) = (&ck.tensors, &w.layout);
        let h = |s: Span<f16>| {
            w.f16[s.range()]
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        let f = |s: Span<f32>| &w.f32[s.range()];

        let emb = ck.f32(&t.encoder.tok_embeddings);
        assert_eq!(h(l.tok_embeddings), f16_of(emb));
        assert_eq!(f(l.emb_norm), ck.f32(&t.encoder.emb_norm));
        // Layer 0's wqkv is only converted (and permuted); the others are folded.
        let k = ck.config.hidden;
        assert!(l.layers[0].qkv_colsum.is_none());
        assert_eq!(
            h(l.layers[0].wqkv),
            f16_of(&permute_rope(ck.f32(&t.encoder.layers[0].wqkv), k))
        );
        for i in [1, 21] {
            let (src, dst) = (&t.encoder.layers[i], &l.layers[i]);
            let qkv = fold_layernorm(ck.f32(&src.wqkv), ck.f32(src.attn_norm.as_ref().unwrap()));
            assert_eq!(
                h(dst.wqkv),
                (permute_rope(&qkv.w, k).iter())
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(f(dst.qkv_colsum.unwrap()), permute_rope(&qkv.colsum, 1));
            let wi = fold_layernorm(ck.f32(&src.wi), ck.f32(&src.mlp_norm));
            assert_eq!(f(dst.wi_colsum), interleave_geglu(&wi.colsum, 1));
            assert_eq!(
                h(dst.wi),
                (interleave_geglu(&wi.w, k).iter())
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(h(dst.wo_mlp), f16_of(ck.f32(&src.wo_mlp)));
            assert_eq!(dst.global, src.global);
        }
        assert_eq!(f(l.head[1].linear2_b), ck.f32(&t.head[1].linear2_b));
        assert_eq!(h(l.scorer.lin2), f16_of(ck.f32(&t.scorer.lin2_w)));
        let hl = &t.head[1];
        let (inp, inp_b) = fold_layernorm_bias(
            ck.f32(&hl.in_proj_w),
            ck.f32(&hl.norm1_w),
            ck.f32(&hl.norm1_b),
            ck.f32(&hl.in_proj_b),
        );
        assert_eq!(f(l.head[1].in_proj_b), inp_b);
        assert_eq!(f(l.head[1].in_proj_colsum), inp.colsum);

        let spans16 = [l.tok_embeddings, l.layers[7].wi, l.scorer.lin2];
        let spans32 = [l.emb_norm, l.layers[7].wi_colsum, l.scorer.lin1_b];
        assert!(
            spans16
                .iter()
                .all(|s| (s.start * 2).is_multiple_of(ALIGN_BYTES))
        );
        assert!(
            spans32
                .iter()
                .all(|s| (s.start * 4).is_multiple_of(ALIGN_BYTES))
        );
        eprintln!(
            "f16: {:.1} MB, f32: {:.1} KB",
            (w.f16.len() * 2) as f64 / 1e6,
            (w.f32.len() * 4) as f64 / 1e3
        );
    }
}
