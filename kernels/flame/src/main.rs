//! Folded stacks for flame graphs of the Rust engines, on typed-decisions requests (julia-rs JSONL),
//! one request at a time as their CLIs serve them:
//!
//!     engine-flame julia-cuda MODEL REQUESTS OUT [--layer-fused] [-n N] [--cpu CPU_OUT]
//!     engine-flame julia-rs   MODEL REQUESTS OUT [-n N] [--threads T] [--precision f32|i16|i8]
//!
//! julia-cuda: GPU time (ns) per kernel and per Rust call stack that launched it (julia_cuda::flame:
//! CUDA events around every launch), the GPU counterpart of megaLaya's torch.profiler flame
//! graphs; with --cpu, also CPU samples of the host. julia-rs: CPU samples (pprof, a SIGPROF timer
//! at 997 Hz: no perf_event access needed) of every thread. Ten requests warm up first, untimed.
//! scripts/engine_flame.py runs this and renders the SVGs.

use std::{
    collections::HashMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use eyre::{WrapErr, bail, eyre};
use julia_rs::sequence::Request;

const USAGE: &str =
    "usage: engine-flame julia-cuda MODEL REQUESTS OUT [--layer-fused] [-n N] [--cpu CPU_OUT]
       engine-flame julia-rs   MODEL REQUESTS OUT [-n N] [--threads T] [--precision f32|i16|i8]";
const WARMUP: usize = 10;
const MAX_LENGTH: usize = 1024;
const HEAD_LENGTH: usize = 512;

struct Args {
    engine: String,
    model: PathBuf,
    requests: PathBuf,
    out: PathBuf,
    n: usize,
    layer_fused: bool,
    cpu: Option<PathBuf>,
    threads: usize,
    precision: String,
}

fn args() -> eyre::Result<Args> {
    let mut it = std::env::args().skip(1);
    let mut pos = vec![];
    let mut a = Args {
        engine: String::new(),
        model: PathBuf::new(),
        requests: PathBuf::new(),
        out: PathBuf::new(),
        n: 200,
        layer_fused: false,
        cpu: None,
        threads: 0,
        precision: "f32".into(),
    };
    while let Some(arg) = it.next() {
        let mut value = || it.next().ok_or_else(|| eyre!(USAGE));
        match arg.as_str() {
            "-n" => a.n = value()?.parse()?,
            "--layer-fused" => a.layer_fused = true,
            "--cpu" => a.cpu = Some(value()?.into()),
            "--threads" => a.threads = value()?.parse()?,
            "--precision" => a.precision = value()?,
            s if s.starts_with('-') => bail!(USAGE),
            _ => pos.push(arg),
        }
    }
    let [engine, model, requests, out] = <[String; 4]>::try_from(pos).map_err(|_| eyre!(USAGE))?;
    (a.engine, a.model, a.requests, a.out) = (engine, model.into(), requests.into(), out.into());
    Ok(a)
}

/// The first `n` + WARMUP requests' lines.
fn lines(path: &Path, n: usize) -> eyre::Result<Vec<String>> {
    let text = fs::read_to_string(path).wrap_err_with(|| path.display().to_string())?;
    let lines: Vec<String> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(n + WARMUP)
        .map(String::from)
        .collect();
    if lines.len() <= WARMUP {
        bail!("{}: need more than {WARMUP} requests", path.display());
    }
    Ok(lines)
}

fn write(path: &Path, lines: &[String]) -> eyre::Result<()> {
    let mut f = fs::File::create(path).wrap_err_with(|| path.display().to_string())?;
    for l in lines {
        writeln!(f, "{l}")?;
    }
    eprintln!("wrote {} ({} stacks)", path.display(), lines.len());
    Ok(())
}

/// pprof's samples as folded stacks ("thread;frame;…;frame count"), root first, from the
/// program's or the worker thread's entry; runtime frames below it are dropped.
fn folded(report: &pprof::Report) -> Vec<String> {
    let mut counts: HashMap<String, isize> = HashMap::new();
    for (frames, &count) in &report.data {
        // frames.frames: innermost first; each entry the inlined symbols at one address
        let mut names: Vec<String> = frames
            .frames
            .iter()
            .flat_map(|syms| syms.iter().map(|s| s.name()))
            .collect();
        names.reverse();
        // Inlined frames carry short names ("main_loop"), others full paths.
        let entry = names.iter().position(|n| {
            n.ends_with("engine_flame::main") || n == "main_loop" || n.ends_with("::main_loop")
        });
        let names = &names[entry.unwrap_or(0)..];
        let thread = if frames.thread_name.starts_with("rayon") {
            "rayon worker"
        } else {
            "main"
        };
        let stack = std::iter::once(thread.to_string())
            .chain(names.iter().map(|n| n.replace([';', ' '], "_")))
            .collect::<Vec<_>>()
            .join(";");
        *counts.entry(stack).or_default() += count;
    }
    let mut lines: Vec<String> = counts
        .into_iter()
        .map(|(k, v)| format!("{k} {v}"))
        .collect();
    lines.sort();
    lines
}

fn sampler() -> eyre::Result<pprof::ProfilerGuard<'static>> {
    Ok(pprof::ProfilerGuardBuilder::default()
        .frequency(997)
        .blocklist(&["libc", "libgcc", "pthread", "vdso"])
        .build()?)
}

#[cfg(feature = "cuda")]
fn julia_cuda(a: &Args) -> eyre::Result<()> {
    use julia_cuda::{Engine, flame};
    let engine =
        Engine::load(&a.model, Some(MAX_LENGTH), HEAD_LENGTH).map_err(|e| eyre!("{e:?}"))?;
    eprintln!(
        "julia-cuda on {} ({})",
        engine.device,
        julia_cuda::ptx_tier()
    );
    let lines = lines(&a.requests, a.n)?;
    let mut cpu = None;
    for (i, line) in lines.iter().enumerate() {
        if i == WARMUP {
            flame::enable(true);
            if a.cpu.is_some() {
                cpu = Some(sampler()?);
            }
        }
        let req: Request = serde_json::from_str(line).wrap_err_with(|| format!("request {i}"))?;
        let seq = engine.sequence(&req).map_err(|e| eyre!("{e:?}"))?;
        engine
            .run(&[seq], a.layer_fused)
            .map_err(|e| eyre!("{e:?}"))?;
    }
    flame::enable(false);
    // The CPU samples first: collecting the GPU stacks (event waits, symbol lookups) would
    // show up in them.
    // (Dropping the guard stops the sampler.)
    let cpu = cpu
        .map(|guard| {
            let report = guard.report().build();
            drop(guard);
            report
        })
        .transpose()?;
    if let (Some(path), Some(report)) = (&a.cpu, cpu) {
        write(path, &folded(&report))?;
    }
    write(&a.out, &flame::collect().map_err(|e| eyre!("{e:?}"))?)?;
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn julia_cuda(_: &Args) -> eyre::Result<()> {
    bail!("this engine-flame is built without julia-cuda (feature `cuda`; see the Makefile)")
}

fn julia_rs(a: &Args) -> eyre::Result<()> {
    let dir = &a.model;
    let model = julia_rs::load_model(
        julia_rs::ModelPaths {
            safetensors_path: &dir.join("model.safetensors"),
            encoder_config_json_path: &dir.join("encoder/config.json"),
            julia_config_json_path: &dir.join("julia_config.json"),
            tokenizer_json_path: &dir.join("tokenizer/tokenizer.json"),
            tokenizer_config_json_path: &dir.join("tokenizer/tokenizer_config.json"),
        },
        a.precision.parse()?,
    )?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(a.threads)
        .thread_name(|i| format!("rayon-{i}"))
        .build()?;
    eprintln!(
        "julia-rs, {} on {} threads",
        a.precision,
        pool.current_num_threads()
    );
    let lines = lines(&a.requests, a.n)?;
    let mut guard = None;
    pool.install(|| -> eyre::Result<()> {
        for (i, line) in lines.iter().enumerate() {
            if i == WARMUP {
                guard = Some(sampler()?);
            }
            let req: Request =
                serde_json::from_str(line).wrap_err_with(|| format!("request {i}"))?;
            model.predict(&req, MAX_LENGTH, HEAD_LENGTH)?;
        }
        Ok(())
    })?;
    let report = guard.expect("more than WARMUP requests").report().build()?;
    write(&a.out, &folded(&report))
}

fn main() -> eyre::Result<()> {
    let a = args()?;
    match a.engine.as_str() {
        "julia-cuda" => julia_cuda(&a),
        "julia-rs" => julia_rs(&a),
        _ => bail!(USAGE),
    }
}
