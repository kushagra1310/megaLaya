//! Requests from stdin, results to stdout: julia-rs's JSONL interface (one request per line,
//! results in the same order with the same fields), so the two engines run the same files and
//! `tools/score.py` compares their outputs. Latency goes to stderr at the end.
//!
//! With the `glide` feature, GLiDE-0.4B's: a request is `{"ids": [...]}` (one question's prompt
//! as GLiDE's tokenizer gives it, [CLS] ... "(" [SEP]; the readout row is the one before [SEP]),
//! a result `{"logits": [255 values]}`. Everything else (the loops, the report) is the same.

use std::{
    io::{BufRead, Write},
    time::Instant,
};

use color_eyre::eyre::Context;
#[cfg(not(feature = "glide"))]
use julia_rs::{
    head::{Answer, answer},
    sequence::{Request, sequence},
};
use julia_rs::sequence::Sequence;
use serde_json::json;

use crate::engine::{EncoderPath, Engine, batches, launch, launch_batch};

/// Answers every request on stdin, one at a time: tokenize, upload the ids, embed, the encoder
/// (as `path` says; `Auto` per the engine's calibration table) and the head (`engine::launch`),
/// download the logits. The engine's buffers are reused by every request.
/// With the engine's `batch_concat`, reads every request first and runs consecutive ones
/// together (`serve_batched`).
pub fn serve(engine: &Engine, path: EncoderPath) -> color_eyre::Result<()> {
    if engine.batch_concat {
        return serve_batched(engine, path);
    }
    let ck = &engine.ck;
    // (tokens, wall ms, GPU ms) per request.
    let mut stats: Vec<(usize, f64, f64)> = vec![];
    let mut out = std::io::stdout().lock();
    for (i, line) in std::io::stdin().lock().lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let at = || format!("line {}", i + 1);
        let t = Instant::now();
        let seq = parse(engine, &line).wrap_err_with(at)?;
        let n = seq.ids.len();
        let pending = launch(
            &engine.stream,
            &engine.kernels,
            &engine.scratch,
            &engine.pool,
            &engine.gpu,
            ck,
            engine.sms,
            &seq,
            engine.resolve(path, n),
            engine.head_full,
            engine.mega_preload,
        );
        let (logits, gpu_ms) = pending.and_then(|p| p.finish()).wrap_err_with(at)?;
        let gpu_ms = f64::from(gpu_ms);
        writeln!(out, "{}", result(&seq, logits))?;
        stats.push((n, t.elapsed().as_secs_f64() * 1e3, gpu_ms));
    }
    out.flush()?;
    report(&stats);
    Ok(())
}

/// A request line as a sequence: julia-rs's request, tokenized.
#[cfg(not(feature = "glide"))]
fn parse(engine: &Engine, line: &str) -> color_eyre::Result<Sequence> {
    let req: Request = serde_json::from_str(line)?;
    sequence(&engine.ck.tokenizer, &req, engine.max_length, engine.head_length)
}

/// A request line as a sequence: GLiDE's token ids, the readout row (the one before [SEP]) as
/// its marker.
#[cfg(feature = "glide")]
fn parse(engine: &Engine, line: &str) -> color_eyre::Result<Sequence> {
    use color_eyre::eyre::{ensure, eyre};
    let v: serde_json::Value = serde_json::from_str(line)?;
    let vocab = engine.ck.config.vocab as u64;
    let ids: Vec<u32> = (v["ids"].as_array().ok_or_else(|| eyre!("no \"ids\" array"))?)
        .iter()
        .map(|x| x.as_u64().filter(|&x| x < vocab).map(|x| x as u32))
        .collect::<Option<_>>()
        .ok_or_else(|| eyre!("ids must be token ids below {vocab}"))?;
    let n = ids.len();
    ensure!(
        n >= 3 && n <= engine.max_length,
        "{n} tokens, not 3 to {}",
        engine.max_length
    );
    Ok(Sequence {
        ids,
        markers: vec![n - 2],
        qtype: julia_rs::head::QType::Choice,
        truncated: false,
    })
}

/// A request's result line: GLiDE's readout logits (a question's probabilities are the softmax of
/// its first n_options).
#[cfg(feature = "glide")]
fn result(_seq: &Sequence, logits: Vec<f32>) -> serde_json::Value {
    json!({ "logits": logits })
}

/// A request's result line (julia-rs's fields).
#[cfg(not(feature = "glide"))]
fn result(seq: &Sequence, logits: Vec<f32>) -> serde_json::Value {
    let (ans, probabilities) = answer(seq.qtype, &logits);
    let mut result = json!({
        "logits": logits,
        "probabilities": probabilities,
        "truncated": seq.truncated,
    });
    match ans {
        Answer::Choice(i) => result["choice"] = i.into(),
        Answer::Score(s) => result["score"] = s.into(),
        Answer::Noul(t) => result["noul"] = t.into(),
    }
    result
}

/// `serve` with `--batch-concat`: reads every request first, then runs consecutive ones as
/// batches of concatenated rows (`engine::batches`, `launch_batch`; up to the engine's
/// `batch_rows` rows), one at a time. A request's latency is its batch's (wall from its run, GPU
/// time) divided by the batch's requests; `report_batches` adds the batches' own times (what a
/// request waits for once its batch starts) and the throughput.
fn serve_batched(engine: &Engine, path: EncoderPath) -> color_eyre::Result<()> {
    let e = engine;
    let ck = &e.ck;
    let mut seqs = vec![];
    for (i, line) in std::io::stdin().lock().lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let at = || format!("line {}", i + 1);
        seqs.push(parse(e, &line).wrap_err_with(at)?);
    }
    let mut stats: Vec<(usize, f64, f64)> = vec![];
    // (requests, rows, wall ms, GPU ms) per batch.
    let mut per_batch: Vec<(usize, usize, f64, f64)> = vec![];
    let mut out = std::io::stdout().lock();
    for group in batches(&seqs, e.batch_rows) {
        let t = Instant::now();
        let p = e.resolve_batch(path, group);
        let (s, k, sc, pool, gpu, sms, hf) =
            (&e.stream, &e.kernels, &e.scratch, &e.pool, &e.gpu, e.sms, e.head_full);
        let pending = match group {
            [seq] => launch(s, k, sc, pool, gpu, ck, sms, seq, p, hf, e.mega_preload),
            _ => launch_batch(s, k, sc, pool, gpu, ck, sms, group, p, hf, e.mega_preload),
        };
        let (logits, gpu_ms) = pending.and_then(|p| p.finish_batch())?;
        let share = group.len() as f64;
        let batch_wall = t.elapsed().as_secs_f64() * 1e3;
        let rows = group.iter().map(|q| q.ids.len()).sum();
        per_batch.push((group.len(), rows, batch_wall, f64::from(gpu_ms)));
        let wall = batch_wall / share;
        for (seq, l) in group.iter().zip(logits) {
            writeln!(out, "{}", result(seq, l))?;
            stats.push((seq.ids.len(), wall, f64::from(gpu_ms) / share));
        }
    }
    out.flush()?;
    report(&stats);
    report_batches(&per_batch);
    Ok(())
}

/// Mean and percentiles of `v`, in ms.
fn percentiles(mut v: Vec<f64>) -> String {
    v.sort_by(f64::total_cmp);
    let at = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    format!(
        "mean {:.3}, p50 {:.3}, p90 {:.3}, p99 {:.3}, max {:.3} ms",
        v.iter().sum::<f64>() / v.len() as f64,
        at(0.5),
        at(0.9),
        at(0.99),
        at(1.0)
    )
}

/// `serve_batched`'s batches: how full they were, their own times (the latency of a request
/// once its batch starts), and the throughput, over the batches after the first (which also
/// loads every kernel).
fn report_batches(batches: &[(usize, usize, f64, f64)]) {
    let Some((_, rest)) = batches.split_first() else {
        return;
    };
    if rest.is_empty() {
        return;
    }
    let b = rest.len() as f64;
    let requests: usize = rest.iter().map(|x| x.0).sum();
    let rows: usize = rest.iter().map(|x| x.1).sum();
    let (wall, gpu): (f64, f64) = (rest.iter().map(|x| x.2).sum(), rest.iter().map(|x| x.3).sum());
    eprintln!(
        "  batches: {} after the first, {:.1} requests and {:.0} rows each on average (largest {} rows)",
        rest.len(),
        requests as f64 / b,
        rows as f64 / b,
        rest.iter().map(|x| x.1).max().unwrap()
    );
    eprintln!(
        "  per batch, wall:                                           {}",
        percentiles(rest.iter().map(|x| x.2).collect())
    );
    eprintln!(
        "  per batch, GPU:                                            {}",
        percentiles(rest.iter().map(|x| x.3).collect())
    );
    eprintln!(
        "  throughput: {:.0} requests/s on the GPU, {:.0} requests/s wall; {:.2} µs per row on the GPU",
        requests as f64 / gpu * 1e3,
        requests as f64 / wall * 1e3,
        gpu * 1e3 / rows as f64
    );
}

/// Latency percentiles, over the requests after the first (which also loads every kernel).
fn report(stats: &[(usize, f64, f64)]) {
    let Some((first, rest)) = stats.split_first() else {
        eprintln!("no requests");
        return;
    };
    let pct = percentiles;
    let tokens: Vec<usize> = stats.iter().map(|s| s.0).collect();
    eprintln!(
        "{} requests, {} tokens on average ({}–{}); the first took {:.1} ms (wall, loading the kernels)",
        stats.len(),
        tokens.iter().sum::<usize>() / tokens.len(),
        tokens.iter().min().unwrap(),
        tokens.iter().max().unwrap(),
        first.1
    );
    if rest.is_empty() {
        return;
    }
    eprintln!(
        "  per request, wall (parse, tokenize, upload, run, download): {}",
        pct(rest.iter().map(|s| s.1).collect())
    );
    eprintln!(
        "  per request, GPU (embed to logits):                         {}",
        pct(rest.iter().map(|s| s.2).collect())
    );
}
