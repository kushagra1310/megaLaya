//! The checkpoint files, read with julia-rs's parsers.
//! An alternative implementation of `julia_rs::load_model` that is
//! suitable for the GPU.
//!
//! With the `glide` feature, GLiDE-0.4B's checkpoint instead (`glide` below): its own layout,
//! no tokenizer (requests come as token ids).

#[cfg(not(feature = "glide"))]
use std::{fs::File, path::Path};

#[cfg(not(feature = "glide"))]
use color_eyre::eyre::{Context, bail, ensure};
#[cfg(not(feature = "glide"))]
use julia_rs::{
    config::ModelConfig,
    safetensors::{Tensor, Weights, parse_header},
    tokenizer::Tokenizer,
};
#[cfg(not(feature = "glide"))]
use memmap2::Mmap;

#[cfg(feature = "glide")]
pub use glide::READOUT;

#[cfg(not(feature = "glide"))]
pub struct Checkpoint {
    map: Mmap,
    /// Offset of the safetensors data section within `map`.
    data_start: usize,
    pub config: ModelConfig,
    /// Where each tensor is in the data section (shapes checked against `config`).
    pub tensors: Weights,
    pub tokenizer: Tokenizer,
}

#[cfg(feature = "glide")]
pub use glide::Checkpoint;

#[cfg(not(feature = "glide"))]
impl Checkpoint {
    /// Opens a checkpoint directory laid out like `model/`.
    pub fn open(dir: &Path) -> color_eyre::Result<Self> {
        let path = |p: &str| dir.join(p);
        let config = ModelConfig::load(&path("encoder/config.json"), &path("julia_config.json"))?;

        let safetensors = path("model.safetensors");
        let file = File::open(&safetensors).wrap_err_with(|| safetensors.display().to_string())?;
        // SAFETY: the file is only read, and not modified while the program runs.
        let map = unsafe { Mmap::map(&file)? };
        let Some(len_bytes) = map.get(0..8) else {
            bail!("model.safetensors is too short");
        };
        let len = u64::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
        let data_start = 8usize.saturating_add(len);
        let Some(header) = map.get(8..data_start) else {
            bail!("model.safetensors header length {len} exceeds file size");
        };
        let tensors = parse_header(header, map.len() - data_start, &config)?;

        let tokenizer = Tokenizer::load(
            &path("tokenizer/tokenizer.json"),
            &path("tokenizer/tokenizer_config.json"),
        )?;
        ensure!(
            tokenizer.vocab_size == config.vocab,
            "tokenizer has {} ids but encoder config says vocab_size is {}",
            tokenizer.vocab_size,
            config.vocab
        );
        Ok(Self {
            map,
            data_start,
            config,
            tensors,
            tokenizer,
        })
    }

    pub fn f32(&self, t: &Tensor) -> &[f32] {
        t.as_f32(&self.map[self.data_start..])
    }

    /// The encoder's tensors.
    pub fn encoder(&self) -> &julia_rs::safetensors::Encoder {
        &self.tensors.encoder
    }
}

/// GLiDE-0.4B (`fastino/GLiDE-0.4B`): a ModernBERT encoder (Ettin-400M) in Hugging Face's layout and
/// a 255-way readout.
/// - `config.json`: ModernBERT's older keys (`global_attn_every_n_layers`, `global_rope_theta`,
///   `local_rope_theta`), not `layer_types` / `rope_parameters`;
/// - `model.safetensors.index.json` and its shards: `model.embeddings.*`, `model.layers.<i>.*`,
///   `model.final_norm.weight`, in bf16;
/// - `readout.safetensors`: `weight`, `[255, hidden]`.
///
/// Every tensor is converted to f32 once, into one buffer, and described with julia-rs's
/// `Tensor` (byte offsets into it) and `Encoder`, so `weights` prepares the encoder as Julia's.
#[cfg(feature = "glide")]
mod glide {
    use std::{collections::HashMap, fs, path::Path};

    use color_eyre::eyre::{Context, bail, ensure, eyre};
    use half::{bf16, f16};
    use julia_rs::{
        config::ModelConfig,
        safetensors::{Encoder, EncoderLayer, Tensor},
    };
    use memmap2::Mmap;
    use serde_json::Value;

    /// Options of the readout (`glide/encoder.py`'s `MAX_OPTIONS`).
    pub const READOUT: usize = 255;

    pub struct Checkpoint {
        /// Every tensor, in f32; a `Tensor`'s `start..end` are byte offsets into it.
        data: Vec<f32>,
        pub config: ModelConfig,
        encoder: Encoder,
        /// `[READOUT, hidden]`.
        pub readout: Tensor,
    }

    /// One safetensors file: its map, data offset, and header.
    struct File {
        map: Mmap,
        data_start: usize,
        header: serde_json::Map<String, Value>,
    }

    impl File {
        fn open(path: &Path) -> color_eyre::Result<Self> {
            let file = fs::File::open(path).wrap_err_with(|| path.display().to_string())?;
            // SAFETY: the file is only read, and not modified while the program runs.
            let map = unsafe { Mmap::map(&file)? };
            let Some(len_bytes) = map.get(0..8) else {
                bail!("{} is too short", path.display());
            };
            let len = u64::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
            let data_start = 8usize.saturating_add(len);
            let Some(header) = map.get(8..data_start) else {
                bail!("{}: header length {len} exceeds the file size", path.display());
            };
            let Value::Object(header) = serde_json::from_slice(header)? else {
                bail!("{}: the header is not an object", path.display());
            };
            Ok(Self { map, data_start, header })
        }

        /// Tensor `name` converted to f32, checked to have `shape`.
        fn get(&self, name: &str, shape: &[usize]) -> color_eyre::Result<Vec<f32>> {
            let t = (self.header.get(name)).ok_or_else(|| eyre!("no tensor `{name}`"))?;
            let dtype = t["dtype"].as_str().unwrap_or("");
            let got: Vec<usize> = (t["shape"].as_array().into_iter().flatten())
                .map(|d| d.as_u64().unwrap_or(0) as usize)
                .collect();
            ensure!(got == shape, "`{name}` has shape {got:?}, expected {shape:?}");
            let offsets = t["data_offsets"].as_array().ok_or_else(|| eyre!("`{name}`: no offsets"))?;
            let (a, b) = (offsets[0].as_u64().unwrap_or(0), offsets[1].as_u64().unwrap_or(0));
            let bytes = (self.map)
                .get(self.data_start + a as usize..self.data_start + b as usize)
                .ok_or_else(|| eyre!("`{name}` is past the end of the file"))?;
            let n: usize = shape.iter().product();
            let width = match dtype {
                "BF16" | "F16" => 2,
                "F32" => 4,
                _ => bail!("`{name}` has dtype {dtype}, expected BF16, F16 or F32"),
            };
            ensure!(bytes.len() == n * width, "`{name}`: {} bytes for {n} values", bytes.len());
            Ok(match dtype {
                "BF16" => (bytes.chunks_exact(2))
                    .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect(),
                "F16" => (bytes.chunks_exact(2))
                    .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect(),
                _ => (bytes.chunks_exact(4))
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            })
        }
    }

    fn config(dir: &Path) -> color_eyre::Result<ModelConfig> {
        let path = dir.join("config.json");
        let v: Value = serde_json::from_slice(&fs::read(&path).wrap_err_with(|| path.display().to_string())?)?;
        let int = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| eyre!("config.json: no {k}"));
        let float = |k: &str| v[k].as_f64().map(|x| x as f32).ok_or_else(|| eyre!("config.json: no {k}"));
        for k in ["norm_bias", "attention_bias", "mlp_bias"] {
            ensure!(v[k] == Value::Bool(false), "config.json: {k} must be false");
        }
        ensure!(v["model_type"] == "modernbert", "config.json: not a ModernBERT encoder");
        let (n_layers, every) = (int("num_hidden_layers")?, int("global_attn_every_n_layers")?);
        Ok(ModelConfig {
            hidden: int("hidden_size")?,
            vocab: int("vocab_size")?,
            n_layers,
            intermediate: int("intermediate_size")?,
            n_heads: int("num_attention_heads")?,
            global: (0..n_layers).map(|i| i % every == 0).collect(),
            local_window: int("local_attention")?,
            rope_theta_global: float("global_rope_theta")?,
            rope_theta_local: float("local_rope_theta")?,
            norm_eps: float("norm_eps")?,
            max_positions: int("max_position_embeddings")?,
            head_layers: 0,
            head_heads: 0,
            head_ff: 0,
        })
    }

    impl Checkpoint {
        /// Opens a GLiDE checkpoint directory (the model repository as downloaded).
        pub fn open(dir: &Path) -> color_eyre::Result<Self> {
            let config = config(dir)?;
            let index = dir.join("model.safetensors.index.json");
            let index: Value = serde_json::from_slice(&fs::read(&index).wrap_err_with(|| index.display().to_string())?)?;
            let weight_map = index["weight_map"].as_object().ok_or_else(|| eyre!("no weight_map in the index"))?;
            let mut files: HashMap<&str, File> = HashMap::new();
            for f in weight_map.values() {
                let f = f.as_str().ok_or_else(|| eyre!("weight_map: not a file name"))?;
                if !files.contains_key(f) {
                    files.insert(f, File::open(&dir.join(f))?);
                }
            }
            let (d, inter, vocab) = (config.hidden, config.intermediate, config.vocab);
            ensure!(d == crate::D, "this build is for hidden size {}, the checkpoint's is {d}", crate::D);
            let mut data: Vec<f32> = vec![];
            let mut used = 0;
            let push = |data: &mut Vec<f32>, v: Vec<f32>| {
                let start = data.len() * 4;
                data.extend(v);
                Tensor { start, end: data.len() * 4 }
            };
            let mut get = |data: &mut Vec<f32>, name: &str, shape: &[usize]| -> color_eyre::Result<Tensor> {
                let file = (weight_map.get(name).and_then(|f| f.as_str()))
                    .ok_or_else(|| eyre!("`{name}` is not in the index"))?;
                used += 1;
                Ok(push(data, files[file].get(name, shape)?))
            };
            let p = "model.";
            let tok_embeddings = get(&mut data, &format!("{p}embeddings.tok_embeddings.weight"), &[vocab, d])?;
            let emb_norm = get(&mut data, &format!("{p}embeddings.norm.weight"), &[d])?;
            let mut layers = Vec::with_capacity(config.n_layers);
            for i in 0..config.n_layers {
                let l = format!("{p}layers.{i}.");
                layers.push(EncoderLayer {
                    attn_norm: if i == 0 {
                        None
                    } else {
                        Some(get(&mut data, &format!("{l}attn_norm.weight"), &[d])?)
                    },
                    wqkv: get(&mut data, &format!("{l}attn.Wqkv.weight"), &[3 * d, d])?,
                    wo: get(&mut data, &format!("{l}attn.Wo.weight"), &[d, d])?,
                    mlp_norm: get(&mut data, &format!("{l}mlp_norm.weight"), &[d])?,
                    wi: get(&mut data, &format!("{l}mlp.Wi.weight"), &[2 * inter, d])?,
                    wo_mlp: get(&mut data, &format!("{l}mlp.Wo.weight"), &[d, inter])?,
                    global: config.global[i],
                });
            }
            let final_norm = get(&mut data, &format!("{p}final_norm.weight"), &[d])?;
            ensure!(
                used == weight_map.len(),
                "the checkpoint has {} tensors, {used} of them used",
                weight_map.len()
            );
            let readout = File::open(&dir.join("readout.safetensors"))?.get("weight", &[READOUT, d])?;
            let readout = push(&mut data, readout);
            Ok(Self {
                data,
                config,
                encoder: Encoder { tok_embeddings, emb_norm, layers, final_norm },
                readout,
            })
        }

        pub fn f32(&self, t: &Tensor) -> &[f32] {
            &self.data[t.start / 4..t.end / 4]
        }

        /// The encoder's tensors.
        pub fn encoder(&self) -> &Encoder {
            &self.encoder
        }
    }
}
