//! The attention kernel's host side (kernels/src/attn.rs is the device side).

use std::sync::Arc;

use color_eyre::eyre::ensure;
use cudarc::driver::{
    CudaFunction, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg,
};
use half::f16;

use crate::D;

/// Heads of 64 dimensions; the kernel's grid has one block row per head.
const HEADS: usize = D / 64;

/// f32 values per thread in a key-range partial of the layer kernel's attention
/// (kernels/src/attn.rs's PART).
pub const PART: usize = 36;

/// `o = attention(qkv)`: `qkv` is `[n, 3·D]` (q and k in the RoPE-permuted order the qkv GEMM
/// writes), `o` is `[n, D]` (views of exactly the
/// request's rows: `n` is taken from their lengths). `window`: keys with |i − j| <= window, or 0 for all (global).
pub fn launch(
    stream: &Arc<CudaStream>,
    f: &CudaFunction,
    qkv: &CudaView<f16>,
    o: &mut CudaViewMut<f16>,
    window: usize,
) -> color_eyre::Result<()> {
    let n = qkv.len() / (3 * D);
    ensure!(
        n > 0 && qkv.len() == n * 3 * D,
        "attention: qkv has {} elements, not whole rows of {}",
        qkv.len(),
        3 * D
    );
    ensure!(
        o.len() == n * D,
        "attention: o has {} elements, not {n} × {D}",
        o.len()
    );
    let cfg = LaunchConfig {
        grid_dim: (n.div_ceil(64) as u32, HEADS as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let (n32, w32) = (n as u32, window as u32);
    let mut launch = stream.launch_builder(f);
    // attention(qkv: *const u16, o: *mut u16, n: u32, window: u32)
    launch.arg(qkv).arg(o).arg(&n32).arg(&w32);
    // SAFETY: qkv is [n, 3·D] and o [n, D] (checked), both cudarc allocations (16-byte aligned);
    // n > 0; the grid covers ⌈n/64⌉ query blocks × 6 heads with the kernel's 128 threads.
    crate::flame::around(
        stream,
        || "attention".into(),
        || unsafe { launch.launch(cfg) },
    )?;
    Ok(())
}

/// Global attention (no window) with the queries from their own rows: `o = attention(q, qkv)`,
/// row i of `o` (`[nq, D]`) for the query in the q third of row i of `q` (`[nq, 3·D]`; only its
/// q third is read), over the keys and values of every row of `qkv` (`[n, 3·D]`). The head's
/// last layer, on its marker rows (`q` holds the gathered rows of `qkv`): each output row is the
/// arithmetic `launch` does for that query.
pub fn launch_rows(
    stream: &Arc<CudaStream>,
    f: &CudaFunction,
    q: &CudaView<f16>,
    qkv: &CudaView<f16>,
    o: &mut CudaViewMut<f16>,
) -> color_eyre::Result<()> {
    let n = qkv.len() / (3 * D);
    let nq = q.len() / (3 * D);
    ensure!(
        n > 0 && qkv.len() == n * 3 * D && nq > 0 && q.len() == nq * 3 * D,
        "attention_rows: q has {} and qkv {} elements, not whole rows of {}",
        q.len(),
        qkv.len(),
        3 * D
    );
    ensure!(
        o.len() == nq * D,
        "attention_rows: o has {} elements, not {nq} × {D}",
        o.len()
    );
    let cfg = LaunchConfig {
        grid_dim: (nq.div_ceil(64) as u32, HEADS as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let (n32, nq32) = (n as u32, nq as u32);
    let mut launch = stream.launch_builder(f);
    // attention_rows(q: *const u16, nq: u32, qkv: *const u16, o: *mut u16, n: u32)
    launch.arg(q).arg(&nq32).arg(qkv).arg(o).arg(&n32);
    // SAFETY: q is [nq, 3·D], qkv [n, 3·D] and o [nq, D] (checked), all cudarc allocations
    // (16-byte aligned); n, nq > 0; the grid covers ⌈nq/64⌉ query blocks × 6 heads with the
    // kernel's 128 threads.
    crate::flame::around(
        stream,
        || "attention_rows".into(),
        || unsafe { launch.launch(cfg) },
    )?;
    Ok(())
}

/// Checks a batch's key bounds: a (start, end) pair for each of `rows` query rows, `bounds`
/// holding at least that many.
fn check_bounds(bounds: &CudaView<u32>, rows: usize, what: &str) -> color_eyre::Result<()> {
    ensure!(
        bounds.len() >= 2 * rows,
        "{what}: {} key bounds for {rows} query rows",
        bounds.len()
    );
    Ok(())
}

/// `launch` on a batch of requests concatenated into `qkv`'s n rows (`attention_seg`): query row
/// i sees the keys `bounds[2i] <= j < bounds[2i + 1]` (its request's rows, from
/// `forward::batch_bounds`), and those within `window` of it if `window` > 0.
pub fn launch_seg(
    stream: &Arc<CudaStream>,
    f: &CudaFunction,
    qkv: &CudaView<f16>,
    o: &mut CudaViewMut<f16>,
    window: usize,
    bounds: &CudaView<u32>,
) -> color_eyre::Result<()> {
    let n = qkv.len() / (3 * D);
    ensure!(
        n > 0 && qkv.len() == n * 3 * D && o.len() == n * D,
        "attention_seg: qkv has {} and o {} elements, not [{n}, 3·{D}] and [{n}, {D}]",
        qkv.len(),
        o.len()
    );
    check_bounds(bounds, n, "attention_seg")?;
    let cfg = LaunchConfig {
        grid_dim: (n.div_ceil(64) as u32, HEADS as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let (n32, w32) = (n as u32, window as u32);
    let mut launch = stream.launch_builder(f);
    // attention_seg(qkv: *const u16, o: *mut u16, n: u32, window: u32, bounds: *const u32)
    launch.arg(qkv).arg(o).arg(&n32).arg(&w32).arg(bounds);
    // SAFETY: as `launch`; bounds has a pair per row (checked), each within 0..=n with the rows
    // of a request contiguous (`forward::batch_bounds`).
    crate::flame::around(
        stream,
        || "attention_seg".into(),
        || unsafe { launch.launch(cfg) },
    )?;
    Ok(())
}

/// `launch_rows` on a batch (`attention_rows_seg`): query i (a gathered marker row) sees the keys
/// `bounds[2i] <= j < bounds[2i + 1]` of `qkv` (its request's rows).
pub fn launch_rows_seg(
    stream: &Arc<CudaStream>,
    f: &CudaFunction,
    q: &CudaView<f16>,
    qkv: &CudaView<f16>,
    o: &mut CudaViewMut<f16>,
    bounds: &CudaView<u32>,
) -> color_eyre::Result<()> {
    let n = qkv.len() / (3 * D);
    let nq = q.len() / (3 * D);
    ensure!(
        n > 0 && qkv.len() == n * 3 * D && nq > 0 && q.len() == nq * 3 * D && o.len() == nq * D,
        "attention_rows_seg: q has {}, qkv {} and o {} elements",
        q.len(),
        qkv.len(),
        o.len()
    );
    check_bounds(bounds, nq, "attention_rows_seg")?;
    let cfg = LaunchConfig {
        grid_dim: (nq.div_ceil(64) as u32, HEADS as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let (n32, nq32) = (n as u32, nq as u32);
    let mut launch = stream.launch_builder(f);
    // attention_rows_seg(q: *const u16, nq: u32, qkv: *const u16, o: *mut u16, n: u32,
    // bounds: *const u32)
    launch
        .arg(q)
        .arg(&nq32)
        .arg(qkv)
        .arg(o)
        .arg(&n32)
        .arg(bounds);
    // SAFETY: as `launch_rows`; bounds has a pair per query (checked), each within 0..=n, the
    // queries of a request contiguous and in request order.
    crate::flame::around(
        stream,
        || "attention_rows_seg".into(),
        || unsafe { launch.launch(cfg) },
    )?;
    Ok(())
}
