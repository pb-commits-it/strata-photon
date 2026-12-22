# Strata Photon

<p align="center">
  <b>Zen 5 AVX-512 VBMI/VNNI MoE assembly kernels, closed-loop NVMe shard thermal pacing, and AMD MWAITX worker parking — layered cleanly on Strata.</b>
</p>

<p align="center">
  <a href="LICENSE"><b>MIT License</b></a> ·
  <a href="benchmarks/RESULTS.md"><b>Measured Results</b></a> ·
  <a href="#what-changed"><b>Patch Architecture</b></a> ·
  <a href="#reproduce-the-cpu-verification"><b>Build &amp; Verify</b></a> ·
  <a href="configs/"><b>128K Reference Configs</b></a> ·
  <a href="docs/README.md"><b>Upstream Strata Docs</b></a>
</p>

> **Upstream credit:** **Strata Photon** is a public fork and standalone engineering patch built on [**`Niko1221/Strata`**](https://github.com/Niko1221/Strata) (`v0.2.15`, base commit `c77572806996349b49995e4f98d41b5294d36a21`, [MIT License](LICENSE)) created by **Niko Veit** ([`@coldniko`](https://x.com/coldniko)). Upstream's `LICENSE` (`Copyright (c) 2026 Niko1221 and the Strata contributors`) is preserved intact, and upstream documentation in [`docs/`](docs/README.md) and the multilingual `README.*.md` files (`README.zh-CN.md`, `README.ja.md`, `README.de.md`, `README.fr.md`, `README.es.md`, `README.pt-BR.md`, `README.pl.md`) describe upstream Strata `v0.2.15`.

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

This fork ports strictly the standalone `~760`-line kernel and runtime patch set onto upstream `v0.2.15`:

### 1. Zen 5 AVX-512 VBMI `2`-Plane Lattice Decoders & `2`-Row Fused Gate+Up Assembly (`0.000 ULP`)
- **`src/kernels/cpu/iq_avx512.cpp` & `include/strata/kernels/cpu/iq_avx512.hpp`:**
  - Compresses `IQ2_S` (`D8` lattice bytes `{0x08, 0x19, 0x2b}` at `2` bits/byte), `IQ3_XXS` (`E8` lattice bytes at `4` bits/byte), and `IQ3_S` (odd lattice magnitudes `{1..15}` at `4` bits/byte) into `.bss` `2`-plane AVX-512 VBMI `VPERMI2B` tables initialized once via `std::call_once` behind `cpu_vbmi_ok()` (`0` static constructors, verified by `tools/check_isa_guard.py`).
  - Pairs `[Gate, Up]` superblock decoding with BMI2 `_pext_u64` high-bit extraction, cutting VBMI byte-permute lookups by `4x` (`IQ2_S`) and `2x` (`IQ3_XXS` / `IQ3_S`).
- **`src/kernels/cpu/zen5_iq_asm.S` (`zen5_iq_gu_2r_nb_nt1_4_asm`):**
  - Self-contained `272`-line System V x86-64 ELF AVX-512 VNNI kernel pairing two output rows across all `nb` superblocks (`nb = 10` for `n_embd = 2,560`) and `1..4` tokens per call (`5..8` tokens run as two zero-spill passes over the decoded `2,240 B` superblock array).
  - Shares each `64 B` `Q8_K` activation load across four projections (`row0` Gate/Up, `row1` Gate/Up) while preserving `ggml-cpu`'s exact `8`-lane integer fold and horizontal float reduction (`0.000 ULP`, `std::memcmp == 0`).
- **`src/kernels/cpu/native_expert.cpp`:**
  - Enables single-pass fused Gate+Up dispatch (`iq512_fused_gu_rows`) for `nt = 1..8` (`STRATA_IQ512_FUSED_MIN=1`, `STRATA_IQ512_FUSED_MAX=8`) with startup `0.000 ULP` self-verification across `n in {512, 2560}`, `nt in {1, 2, 3, 4, 6, 8, 9, 12}`, and even, odd, and single-row spans.

### 2. Closed-Loop Linux NVMe Shard Pacing & Page-Cache Eviction
- **`include/strata/core/nvme_pacer.hpp` & `src/core/expert_source.cpp` (`load_experts_gguf`):**
  - Background RAII `/sys/class/hwmon` `nvme` temperature monitor (`STRATA_ARENA_MAX_NVME_C`, default `67.5 °C`, `72.0 °C` in the `128K` launch profile) with a `1.5 °C` Schmitt-trigger deadband so worker threads pause shard reads cleanly if an NVMe sensor reaches the cap and resume once cooled by `1.5 °C`.
  - Calls `posix_fadvise(..., POSIX_FADV_DONTNEED)` after every `16`-expert GGUF shard chunk so `46.84 GiB` of cold shard reads are evicted from the Linux page cache immediately instead of double-buffering against the resident host arena.
- **`configs/`:**
  - Path-neutral reference configuration (`configs/strata-q8g-128k-lossless.example.json`), launcher (`configs/start-strata-photon.example.sh`), and software telemetry guard (`configs/nvme-thermal-guard.example.py`).

### 3. AMD `MONITORX` / `MWAITX` Hardware Worker Parking
- **`src/kernels/cpu/pool.cpp`:**
  - Probes CPUID leaf `0x80000001` `ECX[29]` (`MWAITX`) on Linux x86-64 and parks idle `ExpertPool` workers in hardware C-state via `MONITORX` (`0F 01 FA`) / `MWAITX` (`0F 01 FB`) armed directly on `&epoch_` (`STRATA_POOL_MWAITX`, default `24,000` cycles; `0` disables).

---

<a id="how-fast-is-it"></a>

## Measured Real-Use Results & Honest Caveats

All figures below were recorded on one `12 GB RTX 5070`, `Ryzen 7 9700X`, `64 GB DDR5`, and one unheatsinked `2 TB NVMe SSD` serving [`rSalone/Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-GGUF`](https://huggingface.co/rSalone/Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-GGUF) (`IQ3_S`, `128K` context). Full methodology, distributions, and SHA-256 log provenance are documented in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

| Metric (real-use multi-day logs) | Prior `0.4.0` | Strata Photon | Observed Outcome |
| --- | ---: | ---: | --- |
| **Long-prompt reading (`>= 4,096` prompt tokens)** | `2,385 tok/s` median (`n = 247`, best `2,710`) | **`2,708 tok/s` median** (`n = 156`, best `3,186`) | **`~14%` faster** median prompt reading (`+13.5%`) |
| **Real-use decode (`>= 128` generated tokens)** | `85.8 tok/s` median (`77.5–100.1` p10–p90, `n = 1,217`) | **`75.4 tok/s` median** (`68.0–86.6` p10–p90, `n = 1,864`) | **Lower median** across uncontrolled workloads (no decode speedup claimed) |
| **MTP speculative draft acceptance** | `66.3%` (`595,106 / 897,919`, `1,325` req) | **`68.3%`** (`922,245 / 1,351,223`, `2,051` req) | `+2.0` percentage points in real use |
| **5-day unheatsinked NVMe temperature (`131,705` samples)** | `61.9 °C` med · `77.9 °C` peak (`0.2% >= 75 °C`) | **`61.9 °C` med · `68.9 °C` p95 · `78.9 °C` peak** | **Stayed under its cap without needing to slow down** (`0% >= 80 °C` pace, `0` thermal stops) |
| **Fused Gate+Up arithmetic parity vs `ggml-cpu`** | `0.000 ULP` | **`0.000 ULP`** (`std::memcmp == 0`) | Bit-identical across `IQ2_S`, `IQ3_XXS`, `IQ3_S` (`nt = 1..12`) |

### What Worked — and What Did Not
- **Where it won:** Long-prompt prefill reading (`>= 4,096` tokens) improved by **`~14%` at the median** (`2,708` vs `2,385 tok/s`) while maintaining `0.000 ULP` bit parity with `ggml-cpu`. Over five days (`Nov 23–28`, `131,705` telemetry samples), the unheatsinked `2 TB NVMe SSD` stayed in the `60s °C` (`61.9 °C` median, `68.9 °C` p95, `78.9 °C` peak) and never reached the `80.0 °C` pacing point or `84.0 °C` stop.
- **Where it did not win (decode):** Typical real-use decode throughput was **lower** (`75.4 tok/s` median across `1,864` requests vs `85.8 tok/s` across `1,217` requests). Because the two multi-day runs served different uncontrolled real workloads and context lengths, this is not a controlled A/B decode benchmark, and **no decode speedup is implied**.
- **Thermal & memory caveats:** The runtime guard's `80 °C` soft-pace and `84 °C` hard-stop thresholds sat above an earlier `75 °C` target (`54` of `131,705` samples, `0.04%`, fell between `75.0 °C` and `78.9 °C`). Across the five-day run, `4` of `9` process stops were low-memory safety exits when host `MemAvailable` dipped under `2,048 MiB` alongside the `46.84 GiB` arena (`5` were deliberate `SIGTERM` stops; `0` were thermal stops). System telemetry disk-write and swap counters are host-wide rather than per-process.
- **Provenance note:** This repository ports the standalone Zen 5 AVX-512 VBMI/VNNI assembly, closed-loop NVMe thermal pacing + `POSIX_FADV_DONTNEED`, and `MONITORX`/`MWAITX` patches cleanly onto upstream `Niko1221/Strata` `v0.2.15` (`c775728`), whereas the preserved Nov 23–28 logs ran those patches inside a private `0.23.0` experimental runtime testbed.

---

<a id="reproduce-the-cpu-verification"></a>
<a id="install"></a>
<a id="build-from-source"></a>

## Build & Reproduce Verification

### 1. Pure-CPU Kernel Parity, Hysteresis & ISA Guard Suite (No GPU Required)

```bash
cmake --preset cpu-check-native
cmake --build --preset cpu-check-native
ctest --preset cpu-check-native --output-on-failure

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

See [`configs/start-strata-photon.example.sh`](configs/start-strata-photon.example.sh) and [`configs/strata-q8g-128k-lossless.example.json`](configs/strata-q8g-128k-lossless.example.json) for a path-neutral `128K` localhost launch template (`127.0.0.1:8091`).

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

- **Upstream repository & releases:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) by **Niko Veit** ([`@coldniko`](https://x.com/coldniko))
- **Upstream guides (`v0.2.15`):** [Documentation index](docs/README.md) · [Install guide](docs/INSTALL.md) · [Build from source](docs/SOURCE_INSTALL.md) · [Models](docs/MODELS.md) · [How Strata works](docs/HOW_IT_WORKS.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)
- **License:** Released under the [MIT License](LICENSE) (`Copyright (c) 2026 Niko1221 and the Strata contributors`).
