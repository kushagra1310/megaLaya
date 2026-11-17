# RTX 5000 Ada (sm_89) batch sweep, 2026-11-17: deviations from L40S-INSTRUCTIONS.md

- GPU: NVIDIA RTX 5000 Ada Generation (100 SMs, 64 MB L2, 32 GB), index 1 of 3. Bare-metal shared server.
  GPU 1 had nothing else on it; GPU 0 ran someone's vLLM at 100% throughout.
- Driver 560.35.05 (CUDA 12.6), older than the ~580 the instructions want. No root, so:
  - PyTorch 2.14.1+cu126 instead of +cu132 (same version); `uv sync` was skipped so it stayed.
  - julia-cuda (cudarc 0.19.10) needs cuEventElapsedTime_v2 (CUDA 12.8 driver API), missing in 560.
    A user-space forwarding libcuda.so.1 (LD_LIBRARY_PATH) maps cuEventElapsedTime_v2 to
    cuEventElapsedTime (same signature); every other symbol is the real driver's. So julia-cuda's
    CUDA-event GPU times come from the v1 call.
- Binaries: the prebuilt julia-cuda-sm_89 / libjulia_cuda-sm_89.so (3b); submodule at f01ac89 (f229c71 + README).
- Python 3.14.0rc2 (uv 0.8.11's newest 3.14).
- Results: all 39 runs ok, julia-cuda --check / --time ok, megalaya check all ok. Only sw_power_cap throttling.

## Optional full run (scripts/measure.sh --gpu 1 --lib keep --baselines), same day

- Env, roofline, check (all 39 ok, baselines included), bench, eval_typed, flame graphs, plots, report: ran in one go.
- At the nsys step, scripts/profile.sh's plain `uv run` re-synced the venv to torch cu132 (unusable on driver 560),
  so the steps from nsys on failed. torch cu126 was reinstalled, and those steps were rerun with measure.sh's own
  commands (measure.log has both attempts, the rerun appended).
- nsys: all 6 timelines captured. ncu: every capture failed with ERR_NVGPUCTRPERM (counters admin-only on this
  host), so the kernel roofline was skipped. Under ncu the julia-cuda backends also miss cuEventElapsedTime_v2
  (ncu loads the real libcuda), moot given the permission error.
- Throttling: one bench row (compile-graphs N=1024 B=5) showed hw_slowdown/hw_thermal; elsewhere only sw_power_cap.
  GPU 0 beside it ran vLLM at 86 C throughout.
