use std::{path::PathBuf, time::Instant};

use color_eyre::eyre::{Context, bail, ensure, eyre};
use julia_cuda::{EncoderPath, Engine, julia_rs::sequence::DEFAULT_HEAD_LENGTH, load_kernels, serve};

const USAGE: &str = "usage: glide-cuda [checkpoint dir [--max-length N] [--layer-fused | --mega] [--batch-concat [--batch-rows N]]] < requests.jsonl
  GLiDE-0.4B (a build with the `glide` feature). Without a checkpoint, only checks that the kernels
  load on GPU 0. With one (the model repository as downloaded), reads every request on stdin, one
  JSON object per line: {\"ids\": [...]}, the token ids of one question's prompt as GLiDE's
  tokenizer gives them ([CLS] ... \"(\" [SEP]; the readout row is the one before [SEP]). Writes one
  line per request: {\"logits\": [255 values]}; a question's probabilities are the softmax of its
  first n_options logits. Latency goes to stderr at the end, as julia-cuda's.
  --max-length N   the longest request (default the model's 7999; sizes the buffers).
  --layer-fused    each encoder layer as one persistent launch instead of five.
  --mega           the embedding and all the encoder layers as one persistent launch.
  --batch-concat   runs consecutive requests together, their rows concatenated into one stream (up
                   to --max-length rows, 32 requests).
  --batch-rows N   lets those batches grow to N rows (at least --max-length; at most 16384).
  --sweep M,M,...  instead of serving: times every GEMM configuration (tile × split-K) on each of
                   a layer's four GEMMs at each row count M, rotating through the layers' weights,
                   next to the one `gemm::choose` picks; then the layer kernel's plans
                   (`profile::sweep`).
  --plan-sweep M,M,...  the layer kernel's plans alone (`--sweep` without its GEMM part).
  --gemm-check M,M,...  instead of serving: runs every GEMM configuration on layer 1's four GEMMs
                   at each row count M and checks it against the 64 × 64 tile without split-K.";

fn main() -> color_eyre::Result<()> {
    color_eyre::install()?;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, flags) = match args.split_first() {
        None => (None, &[][..]),
        Some((dir, flags)) if !dir.starts_with('-') => (Some(PathBuf::from(dir)), flags),
        Some(_) => bail!(USAGE),
    };
    let mut max_length = None;
    let mut path = EncoderPath::PerStep;
    let (mut batch_concat, mut batch_rows) = (false, None);
    let mut sweep_rows: Vec<usize> = vec![];
    let mut sweep_gemms = true;
    let mut check_rows: Vec<usize> = vec![];
    let mut flags = flags.iter();
    while let Some(flag) = flags.next() {
        let mut number = || -> color_eyre::Result<usize> {
            let v = flags.next().ok_or_else(|| eyre!(USAGE))?;
            v.parse().wrap_err_with(|| format!("{flag} {v}"))
        };
        match flag.as_str() {
            "--max-length" => max_length = Some(number()?),
            "--layer-fused" if path == EncoderPath::PerStep => path = EncoderPath::LayerKernel,
            "--mega" if path == EncoderPath::PerStep => path = EncoderPath::Mega,
            "--batch-concat" => batch_concat = true,
            "--batch-rows" => batch_rows = Some(number()?),
            "--sweep" | "--plan-sweep" | "--gemm-check" => {
                let v = flags.next().ok_or_else(|| eyre!(USAGE))?;
                let rows = (v.split(','))
                    .map(|m| m.trim().parse().wrap_err_with(|| format!("{flag} {v}")))
                    .collect::<color_eyre::Result<_>>()?;
                if flag != "--gemm-check" {
                    sweep_rows = rows;
                    sweep_gemms = flag == "--sweep";
                } else {
                    check_rows = rows;
                }
            }
            _ => bail!(USAGE),
        }
    }
    let Some(dir) = dir else {
        let ctx = cudarc::driver::CudaContext::new(0)?;
        load_kernels(&ctx)?;
        return Ok(());
    };
    ensure!(batch_rows.is_none() || batch_concat, "--batch-rows needs --batch-concat");

    let t = Instant::now();
    let mut engine = Engine::load(&dir, max_length, DEFAULT_HEAD_LENGTH)?;
    engine.batch_concat = batch_concat;
    if let Some(rows) = batch_rows {
        engine.set_batch_rows(rows)?;
    }
    let c = &engine.ck.config;
    eprintln!(
        "model: {} layers, hidden {}, intermediate {}, max length {} ({:.0} ms to load)",
        c.n_layers,
        c.hidden,
        c.intermediate,
        engine.max_length,
        t.elapsed().as_secs_f64() * 1e3
    );

    if !sweep_rows.is_empty() {
        return sweep(&engine, &sweep_rows, sweep_gemms);
    }
    if !check_rows.is_empty() {
        return gemm_check(&engine, &check_rows);
    }
    serve::serve(&engine, path)
}

/// `--gemm-check`: every GEMM configuration (tile × split-K) on layer 1's four GEMMs at each of
/// `rows` tokens, all from one state of the buffers (layer 0 run on arbitrary tokens), against
/// the 64 × 64 tile without split-K. With one split a tile's shape doesn't change how any
/// output element is summed (the same mma steps in K order, the same epilogue arithmetic), so
/// the output must match bit for bit; with split-K, within f16 rounding (2⁻⁹ relative, here
/// 2⁻⁸ of the larger magnitude). The row statistics the residual GEMMs add up (atomically, in
/// any order) are compared to 10⁻³ of the largest of their kind.
fn gemm_check(engine: &Engine, rows: &[usize]) -> color_eyre::Result<()> {
    use julia_cuda::{
        D,
        forward::GpuEncoder,
        gemm::{self, Config, Shape},
    };
    let (stream, c) = (&engine.stream, &engine.ck.config);
    let max = rows.iter().copied().max().unwrap_or(0);
    let scratch = gemm::Scratch::new(stream, max)?;
    let inter = c.intermediate;
    let shapes = [
        ("qkv", 3 * D, D),
        ("wo", D, D),
        ("wi", 2 * inter, D),
        ("wo_mlp", D, inter),
    ];
    let mut bad = vec![];
    for &m in rows {
        let ids: Vec<u32> = (0..m as u32).map(|i| 1000 + (i * 7919) % 40000).collect();
        let ids = stream.clone_htod(&ids)?;
        let x = julia_cuda::embed(stream, &engine.kernels, &engine.gpu, &ids, c.norm_eps)?;
        let mut g = GpuEncoder::new(
            stream,
            &engine.kernels,
            &scratch,
            &engine.gpu,
            c.norm_eps,
            c.local_window / 2,
            engine.sms,
            x,
            inter,
        )?;
        g.launch_layer(0)?;
        let x0 = stream.clone_dtoh(&g.x)?;
        let qkv0 = stream.clone_dtoh(&g.qkv)?;
        let m0 = stream.clone_dtoh(&g.m)?;
        let sa0 = stream.clone_dtoh(&g.stats_attn)?;
        let sm0 = stream.clone_dtoh(&g.stats_mlp)?;
        for (gi, &(name, nn, k)) in shapes.iter().enumerate() {
            let reference = Config {
                shape: Shape::S64,
                splits: 1,
            };
            let mut want: Option<(Vec<f32>, Vec<f32>)> = None;
            let mut line = format!("  m {m:5} {name:<6}");
            for cfg in std::iter::once(reference).chain(gemm::configs()) {
                if cfg.splits as usize > k / 32 || !nn.is_multiple_of(cfg.shape.bn()) {
                    continue;
                }
                stream.memcpy_htod(&x0, &mut g.x)?;
                stream.memcpy_htod(&qkv0, &mut g.qkv)?;
                stream.memcpy_htod(&m0, &mut g.m)?;
                stream.memcpy_htod(&sa0, &mut g.stats_attn)?;
                stream.memcpy_htod(&sm0, &mut g.stats_mlp)?;
                g.config = Some(cfg);
                match gi {
                    0 => g.launch_qkv(1)?,
                    1 => g.launch_wo(1)?,
                    2 => g.launch_wi(1)?,
                    _ => g.launch_wo_mlp(1)?,
                }
                let f = |v: Vec<half::f16>, len: usize| -> Vec<f32> {
                    v[..len].iter().map(|x| x.to_f32()).collect()
                };
                let (out, stats) = match gi {
                    0 => (f(stream.clone_dtoh(&g.qkv)?, m * 3 * D), vec![]),
                    1 => (f(stream.clone_dtoh(&g.x)?, m * D), stream.clone_dtoh(&g.stats_attn)?[..2 * m].to_vec()),
                    2 => (f(stream.clone_dtoh(&g.m)?, m * inter), vec![]),
                    _ => (f(stream.clone_dtoh(&g.x)?, m * D), stream.clone_dtoh(&g.stats_mlp)?[..2 * m].to_vec()),
                };
                let Some((wo, ws)) = &want else {
                    want = Some((out, stats));
                    continue;
                };
                let (mut diff, mut worst) = (0usize, 0f32);
                for (a, b) in out.iter().zip(wo) {
                    if a.to_bits() != b.to_bits() {
                        diff += 1;
                        worst = worst.max((a - b).abs() / a.abs().max(b.abs()).max(1e-3));
                    }
                }
                // Relative to the largest Σ (even entries) or Σ² (odd) of any row: a row's Σ can
                // cancel to near 0, where split-K's other rounding is large relative to it.
                let scale = |e: usize| ws.iter().skip(e).step_by(2).fold(1e-3f32, |s, x| s.max(x.abs()));
                let (s0, s1) = (scale(0), scale(1));
                let srel = stats
                    .iter()
                    .zip(ws)
                    .enumerate()
                    .map(|(i, (a, b))| (a - b).abs() / if i % 2 == 0 { s0 } else { s1 })
                    .fold(0f32, f32::max);
                let ok = if cfg.splits == 1 { diff == 0 } else { worst <= 1.0 / 256.0 }
                    && srel <= 1e-3
                    && out.iter().all(|x| x.is_finite());
                line += &format!(" | {} {}{}", cfg, if diff == 0 { "=".to_string() } else { format!("{diff}≠ {worst:.1e}") }, if ok { "" } else { " BAD" });
                if !ok {
                    bad.push(format!("m {m} {name} {cfg}"));
                }
            }
            eprintln!("{line}");
        }
        plan_check(&mut g, &ids, m, &mut bad)?;
    }
    ensure!(bad.is_empty(), "these GEMM configurations are off: {}", bad.join(", "));
    eprintln!("every GEMM configuration matches");
    Ok(())
}

/// `--gemm-check`'s plans: the first two layers (layer 1 has the LayerNorm epilogues), from the
/// embedding of `ids`, through the layer kernel and through the megakernel, under each one's
/// default plan and `LayerPlan::others` (128 × 64 and 128 × 128 tiles among them), against the
/// per-step kernels. The tiles' arithmetic is the per-step kernels' own, but the row statistics
/// are added up in another order (atomics), so the LayerNorms differ in the last bits: within
/// 10⁻² relative (the largest |difference| over the largest |value|) passes, where a misplaced
/// tile would be off by about 1. (Over all 28 layers, on these arbitrary tokens, that order
/// alone grows to 1-4·10⁻², the 64-column plans as much as the others; glide_check measures
/// the answers.) The per-step kernels against themselves, run again, show that noise.
fn plan_check(
    g: &mut julia_cuda::forward::GpuEncoder,
    ids: &cudarc::driver::CudaSlice<u32>,
    m: usize,
    bad: &mut Vec<String>,
) -> color_eyre::Result<()> {
    let stream = g.stream.clone();
    let n_layers = 2;
    let run = |g: &mut julia_cuda::forward::GpuEncoder| -> color_eyre::Result<Vec<f32>> {
        if g.mega {
            g.launch_model(ids, n_layers)?;
        } else {
            let x = julia_cuda::embed(&stream, g.kernels, g.w, ids, g.eps)?;
            stream.memcpy_dtod(&x, &mut g.x)?;
            (0..n_layers).try_for_each(|l| g.launch_layer(l))?;
        }
        let x = stream.clone_dtoh(&g.x)?;
        Ok(x[..m * julia_cuda::D].iter().map(|v| v.to_f32()).collect())
    };
    (g.fused, g.mega, g.plan, g.config) = (false, false, None, None);
    let want = run(g)?;
    let scale = want.iter().fold(1e-3f32, |s, x| s.max(x.abs()));
    let rel = |got: &[f32]| {
        (got.iter().zip(&want))
            .map(|(a, b)| if a.is_finite() { (a - b).abs() } else { f32::INFINITY })
            .fold(0f32, f32::max)
            / scale
    };
    let again = run(g)?;
    eprintln!("  m {m:5} per-step again: {:.1e} vs per-step", rel(&again));
    for mega in [false, true] {
        (g.fused, g.mega, g.plan) = (!mega, mega, None);
        let default = g.default_plan();
        for plan in std::iter::once(default).chain(julia_cuda::forward::LayerPlan::others(default)) {
            g.plan = Some(plan);
            let err = rel(&run(g)?);
            let kind = if mega { "megakernel" } else { "layer kernel" };
            let ok = err <= 1e-2;
            eprintln!("  m {m:5} {kind:<12} {plan}: {err:.1e} vs per-step{}", if ok { "" } else { " BAD" });
            if !ok {
                bad.push(format!("m {m} {kind} {plan}"));
            }
        }
    }
    (g.fused, g.mega, g.plan) = (false, false, None);
    Ok(())
}

/// `--sweep`: GPU µs per call of each GEMM configuration, for streams of `rows` tokens (arbitrary
/// token ids; the GEMMs' time doesn't depend on the values).
fn sweep(engine: &Engine, rows: &[usize], gemms: bool) -> color_eyre::Result<()> {
    use julia_cuda::{D, forward::GpuEncoder, gemm, timing};
    let (stream, c) = (&engine.stream, &engine.ck.config);
    let max = rows.iter().copied().max().unwrap_or(0);
    let scratch = gemm::Scratch::new(stream, max)?;
    let n_layers = engine.gpu.layout.layers.len();
    let shapes = [
        ("qkv", 3 * D, D),
        ("wo", D, D),
        ("wi", 2 * c.intermediate, D),
        ("wo_mlp", D, c.intermediate),
    ];
    eprintln!("GEMM sweep on {} SMs: µs per call (median of 7 batches of 30, rotating through layers 1..{n_layers})", engine.sms);
    let mut warm = false;
    for &m in rows {
        let ids: Vec<u32> = (0..m as u32).map(|i| 1000 + (i * 7919) % 40000).collect();
        let ids = stream.clone_htod(&ids)?;
        let encoder = || -> color_eyre::Result<GpuEncoder<'_>> {
            let x = julia_cuda::embed(stream, &engine.kernels, &engine.gpu, &ids, c.norm_eps)?;
            GpuEncoder::new(
                stream,
                &engine.kernels,
                &scratch,
                &engine.gpu,
                c.norm_eps,
                c.local_window / 2,
                engine.sms,
                x,
                c.intermediate,
            )
        };
        let mut g = encoder()?;
        if !warm {
            timing::warm_up(stream, std::time::Duration::from_millis(500), || g.launch_wi(1))?;
            warm = true;
        }
        let mut chosen_total = 0.0;
        let mut best_total = 0.0;
        for (gi, &(name, nn, k)) in shapes.iter().enumerate().filter(|_| gemms) {
            let launch = |g: &mut GpuEncoder, l: usize| match gi {
                0 => g.launch_qkv(l),
                1 => g.launch_wo(l),
                2 => g.launch_wi(l),
                _ => g.launch_wo_mlp(l),
            };
            let mut row = format!("  m {m:5} {name:<6}");
            let mut best: Option<(f64, gemm::Config)> = None;
            let mut times = vec![];
            for cfg in gemm::configs() {
                if cfg.splits as usize > k / 32 || !nn.is_multiple_of(cfg.shape.bn()) {
                    continue;
                }
                g.config = Some(cfg);
                let mut l = 0;
                let t = timing::time(stream, 5, 7, 30, || {
                    l = l % (n_layers - 1) + 1;
                    launch(&mut g, l)
                })?;
                times.push((cfg, t.median_us));
                if best.is_none_or(|(b, _)| t.median_us < b) {
                    best = Some((t.median_us, cfg));
                }
            }
            g.config = None;
            let chosen = g.config_for(nn, k);
            let ct = times.iter().find(|(c, _)| *c == chosen).map(|t| t.1).unwrap_or(f64::NAN);
            let (bt, bc) = best.unwrap();
            chosen_total += ct;
            best_total += bt;
            for shape in gemm::SHAPES {
                row += &format!(" | {:>9}", shape.label());
                for &(cfg, t) in times.iter().filter(|(c, _)| c.shape == shape) {
                    row += &format!(" {}:{:.0}", cfg.splits, t);
                }
            }
            eprintln!("{row}");
            eprintln!(
                "    chosen {chosen} {ct:.1} µs ({:.2} TFLOP/s); fastest {bc} {bt:.1} µs ({:.2} TFLOP/s)",
                2.0 * (m * nn * k) as f64 / ct / 1e6,
                2.0 * (m * nn * k) as f64 / bt / 1e6
            );
        }
        if gemms {
            eprintln!(
                "  m {m:5}: one layer's four GEMMs, chosen {chosen_total:.0} µs, fastest {best_total:.0} µs"
            );
        }
        // The layer kernel's plans, from a fresh stream (the residual GEMMs above kept adding
        // to this one).
        let best = julia_cuda::profile::sweep(&mut encoder()?)?;
        eprintln!("  m {m:5}: the layer kernel's best plan: {best}");
    }
    Ok(())
}
