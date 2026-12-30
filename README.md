# Strata Photon

<p align="center">
  <b>Zen 5 AVX-512 VBMI/VNNI MoE assembly kernels, closed-loop NVMe shard thermal pacing, and AMD MWAITX worker parking — layered cleanly on Strata.</b>
</p>

<p align="center">
  <a href="LICENSE"><b>MIT License</b></a> ·
  <a href="benchmarks/RESULTS.md"><b>Measured Results</b></a> ·
  <a href="#what-changed"><b>Patch Architecture</b></a> ·
  <a href="#reproduce-the-cpu-verification"><b>Build &amp; Verify</b></a> ·
  <a href="#v02-offline-tooling"><b>v0.2 Offline Tooling</b></a> ·
  <a href="configs/"><b>128K Reference Configs</b></a> ·
  <a href="docs/README.md"><b>Upstream Strata Docs</b></a>
</p>

> **Upstream credit:** **Strata Photon** is a public fork and standalone engineering patch built on [**`Niko1221/Strata`**](https://github.com/Niko1221/Strata) (`v0.2.15`, base commit `c77572806996349b49995e4f98d41b5294d36a21`, [MIT License](LICENSE)) created by **Niko Veit** ([Niko1221](https://github.com/Niko1221)). Upstream's `LICENSE` (`Copyright (c) 2026 Niko1221 and the Strata contributors`) is preserved intact, and upstream documentation in [`docs/`](docs/README.md) and the multilingual `README.*.md` files (`README.zh-CN.md`, `README.ja.md`, `README.de.md`, `README.fr.md`, `README.es.md`, `README.pt-BR.md`, `README.pl.md`) describe upstream Strata `v0.2.15`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/strata-photon-architecture-dark.svg">
    <img src="assets/strata-photon-architecture.svg" alt="Strata Photon system dataflow, long-prompt reading throughput, and five-day NVMe thermal trace" width="100%">
  </picture>
</p>

---

## Why This Patch Exists

Serving [`rSalone/Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-GGUF`](https://huggingface.co/rSalone/Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-GGUF) (`IQ3_S`, `46.84 GiB` expert arena across `48` Mixture-of-Experts layers, weights not redistributed here) at `128K` context on one `12 GB RTX 5070`, `Ryzen 7 9700X`, `64 GB DDR5`, and one unheatsinked `2 TB NVMe SSD` hits four practical systems bottlenecks:

1. **Codebook decode pressure on host MoE rows:** `47` of the `48` MoE layers store Gate and Up projections in lattice i-quant formats (`20` `IQ2_S`, `17` `IQ3_XXS`, `10` `IQ3_S`, plus `1` `IQ4_XS`). Scalar or microcoded gather grid lookups bottleneck single-pass host streaming, while re-ordered floating-point reductions drift from `ggml-cpu`'s single-token reference.
2. **Page-cache double-buffering during `46.84 GiB` GGUF shard loads:** Buffered `fread` calls populate the Linux page cache while copying expert blobs into the `46.84 GiB` host arena on a `64 GB` RAM host, pushing `MemAvailable` toward swap thrash during cold loads.
3. **Unheatsinked NVMe thermal buildup:** Sustained multi-gigabyte shard reads and five-day continuous operation heat an unheatsinked `2 TB NVMe SSD` unless shard reads and runtime telemetry respect hardware thermal thresholds.
4. **Idle CPU worker spin between MoE layer dispatches:** Spinning worker threads on `PAUSE` loops waste package power between layer epochs while waiting on GPU attention and draft phases.

---

<a id="how-does-it-work"></a>
<a id="what-changed"></a>

## What Changed on Top of `Niko1221/Strata @ c775728`

This fork ports strictly the standalone kernel and runtime patch set (`~1,300` added kernel/runtime C++/ASM lines; `~2,300` added lines total including tests, reference configs, and ISA-guard tooling) onto upstream `v0.2.15`:

### 1. Zen 5 AVX-512 VBMI `2`-Plane Lattice Decoders & `2`-Row Fused Gate+Up Assembly (`0.000 ULP`)
- **`src/kernels/cpu/iq_avx512.cpp` & `include/strata/kernels/cpu/iq_avx512.hpp`:**
  - Compresses `IQ2_S` (`D8` lattice bytes `{0x08, 0x19, 0x2b}` at `2` bits/byte), `IQ3_XXS` (`E8` lattice bytes at `4` bits/byte), and `IQ3_S` (odd lattice magnitudes `{1..15}` at `4` bits/byte) into `.bss` `2`-plane AVX-512 VBMI `VPERMI2B` tables initialized once via `std::call_once` behind `cpu_vbmi_ok()` and `has_bmi2()` (no new static constructors; `tools/check_isa_guard.py` passes with `0` violations).
  - Pairs `[Gate, Up]` superblock decoding with BMI2 `_pext_u64` high-bit extraction, cutting VBMI byte-permute lookups by `4x` (`IQ2_S`) and `2x` (`IQ3_XXS` / `IQ3_S`).
- **`src/kernels/cpu/zen5_iq_asm.S` (`zen5_iq_gu_2r_nb_nt1_4_asm`):**
  - Self-contained System V x86-64 ELF AVX-512 VNNI kernel pairing two output rows across all `nb` superblocks (`nb = 10` for `n_embd = 2,560`) and `1..4` tokens per call (`5..8` tokens run as two zero-spill passes over the decoded `2,240 B` superblock array).
  - Shares each `64 B` `Q8_K` activation load across four projections (`row0` Gate/Up, `row1` Gate/Up) while preserving `ggml-cpu`'s exact `8`-lane integer fold and horizontal float reduction (`0.000 ULP`, `std::memcmp == 0`).
- **`src/kernels/cpu/native_expert.cpp`:**
  - Enables single-pass fused Gate+Up dispatch (`iq512_fused_gu_rows`) for `nt = 1..8` (`STRATA_IQ512_FUSED_MIN=1`, `STRATA_IQ512_FUSED_MAX=8`) with startup `0.000 ULP` self-verification across `n in {512, 2560}`, `nt = 1..12`, and even, odd, and single-row spans.

### 2. Closed-Loop Linux NVMe Shard Pacing & Page-Cache Eviction
- **`include/strata/core/nvme_pacer.hpp` & `src/core/expert_source.cpp` (`load_experts_gguf`):**
  - Background RAII `/sys/class/hwmon` `nvme` Composite (`temp1_input`) temperature monitor (`STRATA_ARENA_MAX_NVME_C`, default `67.5 °C`, `72.0 °C` in the `128K` launch profile; `<= 0` disables) that resolves direct `/sys/dev/block/<maj>:<min>` -> NVMe controller hwmon ancestry and conservatively falls back to the highest Composite temperature across all `/sys/class/hwmon` `nvme` sensors (with a one-time `stderr` notice) when the backing device cannot be resolved (such as `dm-crypt`, LVM, btrfs, overlayfs, or non-NVMe mounts; set `STRATA_ARENA_MAX_NVME_C=0` to disable), with a `1.5 °C` Schmitt-trigger deadband, `stderr` pause/resume diagnostics, and a bounded full-stop window (`STRATA_ARENA_MAX_PAUSE_SEC`, default `15.0 s`) that degrades gracefully to per-chunk sleep pacing (`25 ms/chunk`) so an ambiently warm SSD never stalls model loading indefinitely.
  - Calls `posix_fadvise(..., POSIX_FADV_DONTNEED)` after every `16`-expert GGUF shard chunk on Linux so `46.84 GiB` of cold shard reads are evicted from the OS page cache immediately instead of double-buffering against the resident host arena (consequently, a second cold process start re-reads shards from SSD rather than page cache).
- **`configs/`:**
  - Path-neutral reference configuration (`configs/strata-q8g-128k-lossless.example.json`), direct `strata --serve` engine launcher (`configs/start-strata-photon.example.sh`), and software telemetry guard (`configs/nvme-thermal-guard.example.py`).

### 3. AMD `MONITORX` / `MWAITX` Hardware Worker Parking
- **`src/kernels/cpu/pool.cpp`:**
  - Probes CPUID leaf `0x80000001` `ECX[29]` (`MWAITX`) on non-Apple x86-64 GCC/Clang builds and parks idle `ExpertPool` workers in hardware C-state via `MONITORX` (`0F 01 FA`) / `MWAITX` (`0F 01 FB`) armed directly on `&epoch_` (`STRATA_POOL_MWAITX`, default `24,000` cycles; `0` disables). On Zen 5, `pool_stress` exercises `ExpertPool` dispatch with `AMD MONITORX/MWAITX hardware park active (24000 cycles)`, whereas `pool_test` is one of the 6 skipped CTest targets (requiring a local `experts.bin` pack) and no standalone package-power or hardware C-state residency counter test is claimed here.

---

<a id="how-fast-is-it"></a>

## Measured Real-Use Results & Honest Caveats

All figures below were recorded on one `12 GB RTX 5070`, `Ryzen 7 9700X`, `64 GB DDR5`, and one unheatsinked `2 TB NVMe SSD` serving [`rSalone/Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-GGUF`](https://huggingface.co/rSalone/Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-GGUF) (`IQ3_S`, `128K` context). Full methodology, distributions, and SHA-256 log provenance are documented in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

| Metric (real-use multi-day logs) | Prior `0.4.0` | `0.23.0` Photon Testbed *(these patches + unpublished `0.23.0` runtime changes)* | Observed Outcome |
| --- | ---: | ---: | --- |
| **Long-prompt reading (`>= 4,096` prompt tokens)** | `2,385 tok/s` median (`n = 247`, best `2,710`) | **`2,708 tok/s` median** (`2,709` even-`n` midpoint, `n = 156`, best `3,186`) | **`~14%` faster** median prompt reading (`+13.5%` / `+13.6%` on the `0.23.0` testbed) |
| **Real-use decode (`>= 128` generated tokens)** | `85.8 tok/s` median (`77.5–100.1` p10–p90, `n = 1,217`) | **`75.4 tok/s` median** (`68.0–86.6` p10–p90, `n = 1,864`) | **Lower median** across uncontrolled workloads (no decode speedup claimed) |
| **MTP speculative draft acceptance** | `66.3%` (`595,106 / 897,919`, `1,325` req) | **`68.3%`** (`922,245 / 1,351,223`, `2,051` req) | `+2.0` percentage points in real use |
| **5-day unheatsinked NVMe temperature (`131,705` samples)** | `61.9 °C` med · `77.9 °C` peak (`0.2% >= 75 °C`) | **`61.9 °C` med · `68.9 °C` p95 · `78.9 °C` peak** | **Stayed under its cap without needing to slow down** (`0% >= 80 °C` pace, `0` thermal stops) |
| **Fused Gate+Up arithmetic parity vs `ggml-cpu` *(verified on this `v0.2.15` fork)*** | not measured *(default multi-token rows rounded differently)* | **`0.000 ULP`** (`std::memcmp == 0` on this fork) | Bit-identical across `IQ2_S`, `IQ3_XXS`, `IQ3_S` (`nt = 1..12`) |

### What Worked — and What Did Not
- **Where it won:** On the `0.23.0 Photon` testbed against stock `0.4.0`, long-prompt prefill reading (`>= 4,096` tokens) improved by **`~14%` at the median** (`2,708` lower-middle / `2,709` even-`n` midpoint vs `2,385 tok/s`, `+13.5%` / `+13.6%`). On this clean `v0.2.15` fork, the ported Zen 5 AVX-512 VBMI/VNNI fused Gate+Up kernels are CPU-verified at **`0.000 ULP` bit parity** against `ggml-cpu` (`148` of `154` `cpu-check-native` CTest targets pass on Linux x86-64 Zen 5, `6` skip — `2` pack-dependent targets requiring local `pack/full/experts.bin`: `expert_parity` and `pool_test`; `3` trellis targets requiring an optional trellis-enabled `ggml` fork: `native_hadamard_test`, `tq_cpu_parity`, `tq_cpu_parity_avx2`; and `1` Windows-only target: `io_priority_test` — and `0` fail with `--timeout 300` or standalone `routed_stream_test` rerun, as `routed_stream_test` can exceed the preset's `120 s` default timeout under parallel CPU load). Over five days (`Nov 23–28`, `131,705` telemetry samples), the unheatsinked `2 TB NVMe SSD` ran at **`61.9 °C` median** (`44.9–78.9 °C` span, `68.9 °C` p95, `78.9 °C` transient peak) and never reached the `80.0 °C` pacing point or `84.0 °C` stop.
- **Where it did not win (decode):** Typical real-use decode throughput was **lower** (`75.4 tok/s` median across `1,864` requests vs `85.8 tok/s` across `1,217` requests). Because the two multi-day runs served different uncontrolled real workloads and context lengths, this is not a controlled A/B decode benchmark, and **no decode speedup is implied**.
- **Thermal & memory caveats:** The runtime guard's `80 °C` soft-pace and `84 °C` hard-stop thresholds sat above an earlier `75 °C` target (`54` of `131,705` samples, `0.04%`, fell between `75.0 °C` and `78.9 °C`). Across the five-day run, `4` of `9` process stops were low-memory safety exits when host `MemAvailable` dipped under `2,048 MiB` alongside the `46.84 GiB` arena (`5` were deliberate `SIGTERM` stops; `0` were thermal stops). System telemetry disk-write and swap counters are host-wide rather than per-process.
- **Provenance note (`0.23.0` testbed logs vs clean `v0.2.15` port):** The `~14%` long-prompt reading gain and five-day thermal trace above were measured on a private `0.23.0` experimental runtime testbed that carried both these patches and ~`100K` lines of another developer's unpublished experimental changes, compared against `0.4.0`. This public repository ports strictly the standalone Zen 5 AVX-512 VBMI/VNNI assembly, closed-loop NVMe thermal pacing + `POSIX_FADV_DONTNEED`, and `MONITORX`/`MWAITX` patches onto clean upstream `Niko1221/Strata` `v0.2.15` (`c775728`); this exact `v0.2.15` tree is CPU-verified (`0.000 ULP` bit-identical parity, `148` of `154` `cpu-check-native` CTest targets pass on Linux x86-64 Zen 5, `6` skip — `2` pack-dependent targets requiring local `pack/full/experts.bin`: `expert_parity` and `pool_test`; `3` trellis targets requiring an optional trellis-enabled `ggml` fork: `native_hadamard_test`, `tq_cpu_parity`, `tq_cpu_parity_avx2`; and `1` Windows-only target: `io_priority_test` — and `0` fail with `--timeout 300` or standalone `routed_stream_test` rerun, as `routed_stream_test` can exceed the preset's `120 s` default timeout under parallel CPU load, `0` ISA-guard violations, offline `sm_86;120` CUDA build) and has not yet been benchmarked end-to-end on GPU in isolation.

---

<a id="reproduce-the-cpu-verification"></a>
<a id="install"></a>
<a id="build-from-source"></a>

## Build & Reproduce Verification

### 1. Pure-CPU Kernel Parity, Hysteresis & ISA Guard Suite (No GPU Required)

```bash
cmake --preset cpu-check-native
cmake --build --preset cpu-check-native
# --timeout 300 prevents routed_stream_test from exceeding the preset's 120 s timeout under parallel CPU load
ctest --preset cpu-check-native --timeout 300 --output-on-failure

# Run the standalone Zen 5 0.000 ULP parity & fallback checks directly:
./build/cpu-check-native/zen5_iq_gu_parity_test
STRATA_NO_ZEN5_ASM=1 ./build/cpu-check-native/zen5_iq_gu_parity_test
STRATA_NO_IQ512_VBMI=1 ./build/cpu-check-native/zen5_iq_gu_parity_test

# Run the synthetic /sys/class/hwmon NVMe hysteresis test & ELF ISA guard audit:
./build/cpu-check-native/nvme_pacer_hysteresis_test
python3 tools/check_isa_guard.py build/cpu-check-native/libstrata_kernels_cpu.a
```

### 2. CUDA Engine Build (`sm_86` / Blackwell `sm_120`)

```bash
cmake --preset cuda-compile -B build/cuda-compile \
  -DCMAKE_CUDA_ARCHITECTURES="86-real;120-real"
cmake --build build/cuda-compile --target strata
```

See [`configs/start-strata-photon.example.sh`](configs/start-strata-photon.example.sh) (direct `strata --serve` engine launcher using `--native`, `--pack`, `--max-context 131072`, `--prefill auto`, `--spec 4`, `--spec-min-p 0.5`, and optional `--mtp <mtp-dir>` via `STRATA_MTP_DIR` for MTP drafting) and [`configs/strata-q8g-128k-lossless.example.json`](configs/strata-q8g-128k-lossless.example.json) for the `128K` reference profile; to expose a localhost OpenAI/Anthropic HTTP API on `127.0.0.1:8091`, run `python3 -m serve.server --engine strata --config <strata-config.json> --host 127.0.0.1 --port 8091`.

---

<a id="v02-offline-tooling"></a>

## v0.2 Offline Verification & Systems Tooling

All `v0.2` tools run offline on CPU with Python 3.10+ standard library only (zero network fetches, zero GPU required, zero paid services). Local CMake presets (`cpu-check` / `cpu-check-native`) use `cmake` and `ninja` pinned in [`requirements-build.txt`](requirements-build.txt) when built via CMake, or individual C++ tests can be compiled directly with `g++`.

### 1. NVMe Cold-Load Pacer FSM & Synthetic Trace Simulator

- **`NvmePacerFsm` (`include/strata/core/nvme_pacer.hpp`):** Pure, clock-injected 3-state thermal gate (`FullSpeed` -> `Paused` -> `PacedFallback` -> `FullSpeed`) extracted from `ArenaNvmePacer` while keeping `fsm_` strictly under `mu_` and retaining lock-free `paused_` / `paced_fallback_` atomics for reader threads.
- **Shared golden transition vectors:** [`tests/data/nvme_pacer_fsm_vectors.txt`](tests/data/nvme_pacer_fsm_vectors.txt) drives both the deterministic C++ virtual-clock test (`tests/core/nvme_pacer_fsm_test.cpp`, registered as CTest target `nvme_pacer_fsm_test` in both `cpu-check` and `cpu-check-native`) and the Python simulator test suite (`tools/test_nvme_pacer_sim.py`).
- **Operator trace simulator ([`tools/nvme_pacer_sim.py`](tools/nvme_pacer_sim.py)):** Models multi-reader cold arena loads (`46.84 GiB`, `48` layers x `3` roles x `32` chunks ~= `10.41 MiB/chunk`, `1.03 GiB/s` baseline, `6` default readers or `--readers 16` for the unbuffered path) across synthetic profiles (`cool`, `spike`, `sawtooth`, `ambient-hot`, illustrative `rc`) or replays numeric `runtime-telemetry-*.jsonl` logs against pacer and runtime-guard thresholds (`--profile-json`). Every simulator report is explicitly labeled as a **synthetic model — not a hardware measurement**.

```bash
# Deterministic C++ virtual-clock FSM test (zero sleeps) & Python simulator suite:
g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude tests/core/nvme_pacer_fsm_test.cpp -o /tmp/nvme_pacer_fsm_test
/tmp/nvme_pacer_fsm_test tests/data/nvme_pacer_fsm_vectors.txt
python3 tools/nvme_pacer_sim.py --profile ambient-hot --format text
python3 -m pytest -q -p no:cacheprovider tools/test_nvme_pacer_sim.py
```

### 2. Prompt-Cache Prefix-Hit & Prefill-Chunking Offline Trace Analyzer

- **CLI ([`tools/photon_trace_analyzer.py`](tools/photon_trace_analyzer.py)):** Parses strictly numeric telemetry fields across engine `stderr` logs, `serve/server.py` request echoes (`cancelled = None` unknown), engine `stdout` protocol streams (`RESUME` / `PP` / `DONE`), and numeric JSONL traces.
- **Analytics & exact header parity:** Computes nearest-rank quantiles (`median_lower`, `median_midpoint`, `p10`, `p90`, `p95`, aggregate MTP draft acceptance, cold-start vs warm-prefix reuse) over completed requests (`gen >= 1`, non-cancelled by default), evaluates the pure chunking functions of [`include/strata/prefill/equal_cut_rule.hpp`](include/strata/prefill/equal_cut_rule.hpp) (`pure_equal_cut_rule_arithmetic_only` scope; live chunk choice also depends on `equal_cut::pick`, VRAM loan fit, and runtime `stream_all_min_tokens()`), and replays conversation-cache checkpoint eviction (`lru` vs `spread`, with `--prompt-cache-tail` and `--pin-prefix`) matching [`include/strata/program/conv_cache.hpp`](include/strata/program/conv_cache.hpp).

```bash
python3 tools/photon_trace_analyzer.py <trace.log> --cut compare --cache-replay --format json
python3 -m pytest -q -p no:cacheprovider tools/test_photon_trace_analyzer.py
```

### 3. Launch-Profile JSON Schema & Grounded Hardware-Fit Validator

- **Schema ([`configs/launch-profile.schema.json`](configs/launch-profile.schema.json)) & CLI ([`tools/validate_photon_config.py`](tools/validate_photon_config.py)):** Validates `strata-photon/launch-profile/v1` profiles against Draft 2020-12 schema constraints (`draft_mode` in `auto | mtp | dflash2 | off`), `src/program/generate.cpp` CLI flags (with distinct `--serve` reasons for `--spec`, `--prefill`, `--native`, and `--max-context`), `data/settings-register.json` active settings, fused type IDs (`{16, 17, 18, 21, 22}`), thermal monotonicity, `--example-mode` path neutrality, and loopback bind-host guidance.
- **Grounded RAM/VRAM estimates:** Computes static RAM and VRAM budgets from the codebase's own constants (`4.44 GiB` Flash-Next dense weights excluding 32K `int8` KV cache, `1,082 MiB` MTP / `890 MiB` DFlash2 drafter, `700 MiB` reserve, `256 MiB` late alloc, `10 GiB` system headroom, `2 GiB` staging, and `auto_conversation_cache_mib`). The host RAM advisory is explicitly labeled as a **conservative estimate** (the `10 GiB` headroom overlaps part of engine staging and conversation-cache sizing starts from post-load RAM) — on the `64 GB` reference profile it exits `0` under `--example-mode` while surfacing the tight-RAM advisory consistent with the published `< 2,048 MiB` safety stops (and exits `1` under `--strict`).

```bash
python3 tools/validate_photon_config.py configs/strata-q8g-128k-lossless.example.json --example-mode --format text
python3 -m pytest -q -p no:cacheprovider tools/test_validate_photon_config.py
```

### 4. Deduplicated Zen 5 / AVX2 / Scalar `0.000 ULP` Kernel Parity Expansion

- **Dedicated parity binary ([`tests/core/photon_isa_parity_test.cpp`](tests/core/photon_isa_parity_test.cpp)):** Complements the existing CPU parity targets (`iq_avx2_parity`, `q8k_quant_parity`, `iq_avx1_parity`, `iq512_gather_parity`, `native_arithmetic_parity` [`8` CTest modes], and `zen5_iq_gu_parity_test` [`3` CTest modes, untouched]) across three deduplicated legs:
  - **Leg A (Exact-dyadic cross-contract `0.000 ULP` identity):** Runtime-asserts the `< 2^24` exact-FP32 bound per row and proves `std::memcmp == 0` linking `strata::quant::dot_kernel(..., Arith::Generic, Isa::Scalar)` == `dot_kernel(..., Arith::Avx2, Isa::Avx2)` == `iq256x_rows` / `iq256_gu_rows_exact_one` == `iq128_gu_rows` / `iq128_down_rows` == `iq512_fused_gu_rows` / `iq512_reference_gu_rows` / `q50_512_down_rows` == `ggml-cpu` `vec_dot` across Gate+Up `{16, 17, 18, 21, 22}` (`n in {256, 512, 2560}`) and Down `{20, 6, 42}` (`n in {64, 640}`).
  - **Leg B (New fused types, tile boundaries & degenerate edges):** Covers fused AVX-512 types `{16 (IQ2_XXS), 17 (IQ2_XS)}` alongside `{18, 21, 22}` across `nb in {1, 16, 17}` (`n in {256, 4096, 4352}`, crossing the ASM `sb_arr[16]` upper bound into C++ fallback), `nt in {1, 4, 8, 9, 16, 17}` (`t_chunk += 16` boundary), singleton/odd row spans with `-777.25f` sentinel guards, and zero/negative/saturated degenerate edges at `0.000 ULP` within `Arith::Avx2`.
  - **Leg C (Forced-scalar fallback dispatch proof):** Under `STRATA_FORCE_ISA=sse`, verifies Strata's ISA probes (`cpu_avx512_ok`, `cpu_avx2_ok`, `cpu_avx1_ok`, `zen5_iq_asm_supported`) are capped and `native_gu_rows` / `native_down_rows` match `Arith::Generic` (`STRATA_OWN_CPU_QUANT=ON`) or `ggml-cpu` (`OFF`) across `{16, 17, 18, 21, 22} x {20, 6, 42}`, `nt = 1..8`.
- **CTest matrix delta & CI scope:** `cpu-check` gains `+1` test (`nvme_pacer_fsm_test`), while `cpu-check-native` gains `+6` tests total (`nvme_pacer_fsm_test` plus `photon_isa_parity_test`, `_avx2`, `_no_asm`, `_no_vbmi`, and `_scalar`; timeout `180 s`). All 5 modes measured `PASS (0.000 ULP)` directly via GCC 13.3.0 on Linux x86-64 Zen 5 (`9–81 ms` per mode; `tools/check_isa_guard.py` reported `0` violations on `libstrata_kernels_cpu.a`). Note that `.github/workflows/check.yml` (`cpu-check`) and `backends.yml` (`STRATA_BUILD_TESTS=OFF`) do not build `photon_isa_parity_test`.

```bash
cmake --preset cpu-check-native
cmake --build --preset cpu-check-native --target photon_isa_parity_test zen5_iq_gu_parity_test
ctest --preset cpu-check-native -R 'photon_isa_parity|zen5_iq_gu_parity|isa_guard_check' --parallel 4 --timeout 300 --output-on-failure
```

### 5. Cross-Platform Interleaved CPU Throughput & Thermal-Governor Micro-Bench

- **CLI ([`tools/photon_cpu_microbench.py`](tools/photon_cpu_microbench.py)):** Interleaves four ISA arms (`zen5_asm`, `avx512_vbmi_cpp`, `avx512_no_vbmi`, `avx2_forced`) via deterministic cyclic rotation (`arms[r % len:] + arms[:r % len]`) over `kq_cpu_bench` (and optionally `quant_bench` via `--include-quant-bench`), defaulting to `--part gu` across `iq3_s/iq4_nl,iq2_s/iq4_nl,iq3_xxs/iq4_nl` (`/iq4_nl` is a representative down-projection default) with `--inner-reps 1` so each outer round captures a true individual run. `zen5_asm` exercises Strata's System V ELF64 AVX-512 assembly path (`zen5_iq_asm.S`) on Linux x86-64 CPUs with AVX-512 F/DQ/BW/VL/VNNI/VBMI/VPOPCNTDQ + BMI2 (on non-ELF hosts such as Windows MSVC or macOS, `zen5_iq_asm.S` is not compiled in, so `zen5_asm` falls back to the C++ AVX-512 path).
- **Honest ISA gating, fail-closed parsing & strict provenance separation:** Detects host CPU ISA flags (`/proc/cpuinfo` or `--cpu-flags`) and verifies `kq_cpu_bench`'s `(avx2 N, avx512 N)` banner per invocation; whenever the host lacks required AVX-512 ISA, `zen5_asm`, `avx512_vbmi_cpp`, and `avx512_no_vbmi` are skipped or marked `unavailable` with no speedups computed (AVX2 fallback runs are never mislabeled as AVX-512). Fails closed (`status: "error"`, exit code `1`) if any live arm exits `0` with `0` parsed result rows (e.g., a mistyped `--pairs` format). Samples Linux CPU frequency governor, `scaling_cur_freq`, `k10temp`/`coretemp`/`zenpower`, NVMe Composite `temp1_input`, and `MemAvailable` (gracefully `null`/`unavailable` on non-Linux hosts), supports an optional between-round `--cooldown-c` gate, omits hostname/username and redacts repo/home paths in JSON/Markdown reports, reports `status: "not_run"` with build commands when binaries are absent (zero fabricated numbers), and keeps `--include-pacer-sim` OFF by default (when explicitly enabled, segregates the synthetic block with `"synthetic_not_measured": true`).

```bash
python3 tools/photon_cpu_microbench.py --dry-run --quick --format json
python3 tools/photon_cpu_microbench.py --build-dir build/cpu-check-native --quick --format text
python3 -m pytest -q -p no:cacheprovider tools/test_photon_cpu_microbench.py
```

---

<a id="models"></a>
<a id="the-other-sizes"></a>
<a id="option-a-the-strata-app"></a>
<a id="option-b-the-terminal-one-line"></a>
<a id="option-c-let-your-ai-set-it-up"></a>
<a id="hardware"></a>
<a id="what-you-need"></a>
<a id="tools"></a>
<a id="using-it"></a>
<a id="guides"></a>
<a id="something-went-wrong"></a>
<a id="help"></a>
<a id="support-strata"></a>

## Upstream Strata Documentation & License

- **Upstream repository & releases:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) by **Niko Veit** ([Niko1221](https://github.com/Niko1221))
- **Upstream guides (`v0.2.15`):** [Documentation index](docs/README.md) · [Install guide](docs/INSTALL.md) · [Build from source](docs/SOURCE_INSTALL.md) · [Models](docs/MODELS.md) · [How Strata works](docs/HOW_IT_WORKS.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)
- **License:** Code released under the [MIT License](LICENSE) (`Copyright (c) 2026 Niko1221 and the Strata contributors`); embedded SVG diagram fonts (`Instrument Serif`, `Inter Tight`, `IBM Plex Mono`) licensed under the [SIL Open Font License 1.1](assets/FONTS.md).
