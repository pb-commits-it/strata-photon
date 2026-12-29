# Measured Results & Provenance (`Strata Photon`)

**Upstream Engine Base:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.15`, commit `c77572806996349b49995e4f98d41b5294d36a21`, [MIT License](../LICENSE)) by **Niko Veit** ([Niko1221](https://github.com/Niko1221))  
**Served Model (named as published; weights not redistributed):** [`rSalone/Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-GGUF`](https://huggingface.co/rSalone/Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-GGUF) (`IQ3_S`, `46.84 GiB` expert arena, `128K` context)  
**Hardware Profile:** Recorded on one `12 GB RTX 5070` (`GDDR7`, `sm_120`, `PCIe 4.0 x16` at `28.9 GB/s`), `AMD Ryzen 7 9700X` (`8C/16T` Zen 5), `64 GB DDR5`, and one unheatsinked `2 TB NVMe SSD`.

---

## 1. Summary of Preserved Multi-Day Real-Use Logs

All runtime throughput and thermal figures come from preserved numeric engine timing logs and `~3.14 s` host hardware telemetry (`Nov 22–28`, zero prompt or completion text stored):

| Measurement | Prior `0.4.0` Build (`Nov 22–23`) | `0.23.0` Photon Testbed (`Nov 23–28`, *these patches + unpublished `0.23.0` runtime changes*) | Delta / Verdict |
| --- | ---: | ---: | --- |
| **Total logged requests (`gen >= 1`)** | `1,325` requests | `2,051` requests | Uncontrolled real-use sessions |
| **Long-prompt reading (`read >= 4,096` tok), median** | `2,385 tok/s` (`2,384.7`, `n = 247`) | **`2,708 tok/s`** (`2,707.6` rank `77`, `2,709` / `2,709.4` even-`n` midpoint, `n = 156`) | **`+13.5%` / `+13.6%` (`~14%` faster)** |
| **Long-prompt reading (`read >= 4,096` tok), best** | `2,710 tok/s` (`2,709.7`) | **`3,186 tok/s`** (`3,186.3`) | Single-request upper bound |
| **Real-use decode (`gen >= 128` tok), median** | `85.8 tok/s` (`n = 1,217`) | **`75.4 tok/s`** (`n = 1,864`) | **Lower median** (uncontrolled workloads; no decode speedup claimed) |
| **Real-use decode (`gen >= 128` tok), middle 80% (`p10–p90`)** | `77.5 – 100.1 tok/s` | **`68.0 – 86.6 tok/s`** | Real-use spread across prompt depths |
| **MTP speculative draft acceptance** | `66.3%` (`595,106 / 897,919`) | **`68.3%`** (`922,245 / 1,351,223`) | `+2.0` percentage points |
| **NVMe SSD temperature, median / p95** | `61.9 °C` / `69.9 °C` (`57,889` samples) | **`61.9 °C` / `68.9 °C`** (`131,705` samples) | Unheatsinked `2 TB NVMe SSD` |
| **NVMe SSD temperature, peak** | `77.9 °C` (`77.85 °C`) | **`78.9 °C`** (`78.85 °C`, sample `4,606`) | Below `80.0 °C` soft-pace cap |
| **NVMe samples `>= 75.0 °C`** | `0.20%` (`115 / 57,889`) | **`0.04%`** (`54 / 131,705`) | Brief transient excursions |
| **NVMe samples `>= 80.0 °C` (soft pace) / `>= 84.0 °C` (stop)** | `0%` / `0%` | **`0%` / `0%`** | **Stayed under its cap without needing to slow down** |
| **Thermal shutdowns / stops** | `0` | **`0`** | `4` low-memory (`< 2,048 MiB`), `5` `SIGTERM` |

---

## 2. Raw Artifact Checksums & Line Citations

Every number in the table above maps to a preserved telemetry artifact verified by SHA-256:

1. **`strata-q8g-0230/engine-128k.log`**
   - **SHA-256:** `1decd2063ee77cb23fa995643e848851e93d9422b2e46ffc84462c942f5f79fe` (`2,304,450` bytes, `17,185` lines)
   - **Hardware & startup lines (`1–33`):** `PCIe probe: 28.9 GB/s host->device` (line `5`), `NVIDIA GeForce RTX 5070` (`12 GB`, `sm_120`, line `23`), `loaded 46.84 GiB at 1.03 GiB/s` (`q8g` `IQ3_S`, line `26`), `AMD MONITORX/MWAITX hardware park active (24000 cycles)` (line `28`).
   - **Long-prompt reading (`read >= 4,096` tokens, `n = 156`):** lower-middle rank `77` at line `217` (`90945 read in 33588 ms (2707.6 tok/s)` -> `2,708 tok/s`; rank `78` at line `12067` `2711.1 tok/s`, even-`n` midpoint `2,709.35 tok/s`); best at line `428` (`24374 read in 7650 ms (3186.3 tok/s)` -> `3,186 tok/s`).
   - **Real-use decode (`gen >= 128` tokens, `n = 1,864` of `2,051` requests):** exact median at lines `2416` and `3702` (`75.4 tok/s`); `p10` at line `6973` (`68.0 tok/s`); `p90` at line `9962` (`86.6 tok/s`).
   - **MTP draft acceptance (`2,051` requests):** `922,245` accepted of `1,351,223` proposed draft tokens (`68.25%` -> `68.3%`).
2. **`strata-q8g-040/engine-128k.log`**
   - **SHA-256:** `5b08702388461aed2fbb597f3378b0606a446ea7058270dc52119c222ea499e6` (`1,324,665` bytes, `9,745` lines)
   - **Long-prompt reading (`read >= 4,096` tokens, `n = 247`):** exact median rank `123` at line `4445` (`80592 read in 33795 ms (2384.7 tok/s)` -> `2,385 tok/s`); best at line `3067` (`6088 read in 2247 ms (2709.7 tok/s)` -> `2,710 tok/s`).
   - **Real-use decode (`gen >= 128` tokens, `n = 1,217` of `1,325` requests):** exact median at line `6911` (`85.8 tok/s`); `p10` at line `2419` (`77.5 tok/s`); `p90` at line `1023` (`100.1 tok/s`).
   - **MTP draft acceptance (`1,325` requests):** `595,106` accepted of `897,919` proposed draft tokens (`66.28%` -> `66.3%`).
3. **`strata-q8g-0230/runtime-telemetry-128k.jsonl`**
   - **SHA-256:** `e0e5214917b700849970e05d7fe881f4e47fb95ad4a103e9cc9da64a52100cbf` (`153,405,628` bytes, `131,705` lines, `~114.9` hours across `Nov 23–28`)
   - **`nvme_c` distribution:** min `44.85 °C` (`44.9 °C`), median `61.85 °C` (`61.9 °C`), p95 `68.85 °C` (`68.9 °C`), peak `78.85 °C` (`78.9 °C`) at line `4606` (logged span `44.9–78.9 °C`); `>= 75.0 °C` in `54` samples (`0.0410%`); `>= 80.0 °C` in `0` samples; `>= 84.0 °C` in `0` samples.
   - **Process stop events (`stop_reason`, `9` total):** `4` low-memory safety stops (`stop_reason: "MemAvailable below 2048 MiB"` at lines `50632`, `97197`, `126041`, `131705`), `5` deliberate `signal 15` (`SIGTERM`) stops (lines `2600`, `2713`, `2833`, `4735`, `126114`), and `0` thermal stops.
4. **`strata-q8g-040/runtime-telemetry-128k.jsonl`**
   - **SHA-256:** `471e45ab503a91950a910872b470559d5fa4345f2e3bb1817340084a37bd8ac8` (`67,092,368` bytes, `57,889` lines across `Nov 22–23`)
   - **`nvme_c` distribution:** median `61.85 °C`, p95 `69.85 °C`, peak `77.85 °C` (`77.9 °C`) at line `1622`; `>= 75.0 °C` in `115` samples (`0.1987%` -> `0.2%`); `>= 80.0 °C` in `0` samples; `1` low-memory stop at line `57889`.

---

## 3. Limitations, Non-Claims & Codebase Provenance

1. **No decode speedup claim:** Real-use median decode was lower in the Nov 23–28 period (`75.4` vs `85.8 tok/s`). Because both logs come from live multi-day usage with varying prompt lengths, cache hit rates, and concurrency rather than an isolated fixed-prompt benchmark, neither a decode speedup nor an apples-to-apples decode regression ratio can be claimed from those logs. Single-request burst outliers are excluded from headline claims.
2. **Thermal guard configuration vs earlier target:** Runtime soft-pacing (`80.0 °C`) and hard-stop (`84.0 °C`) thresholds were configured above an earlier `75 °C` target. The unheatsinked NVMe SSD stayed under its configured cap without needing to slow down (`0` samples `>= 80.0 °C`), while `0.04%` of samples (`54 / 131,705`) briefly reached `75.0–78.9 °C`. During cold GGUF shard loading on Linux, `ArenaNvmePacer` resolves direct `/sys/dev/block/<maj>:<min>` -> NVMe controller hwmon ancestry for the backing drive's Composite (`temp1_input`) sensor and conservatively falls back to the highest Composite temperature across all `/sys/class/hwmon` `nvme` sensors (with a one-time `stderr` notice) when the backing device cannot be resolved (such as `dm-crypt`, LVM, btrfs, overlayfs, or non-NVMe mounts; set `STRATA_ARENA_MAX_NVME_C=0` to disable), with a `67.5 °C` default cap (`72.0 °C` in `configs/strata-q8g-128k-lossless.example.json`), `1.5 °C` hysteresis, `stderr` transition logging, and a bounded `15.0 s` pause (`STRATA_ARENA_MAX_PAUSE_SEC`) that falls back to `25 ms/chunk` paced reads if an ambiently warm SSD stays above the cap.
3. **Host memory pressure on `64 GB DDR5`:** Holding a `46.84 GiB` resident expert arena alongside `128K` context buffers on a `64 GB` Linux system leaves limited headroom for concurrent host processes; `4` clean restarts were triggered by the `< 2,048 MiB` `MemAvailable` guard before kernel swap thrash could occur.
4. **Host-wide OS counters:** Disk-write and swap telemetry fields measure the entire Linux host (`444 MiB` host swap was already allocated at sample `1` before the run) and cannot be attributed solely to the inference engine.
5. **Clean fork provenance (`v0.2.15` port vs `0.23.0` testbed):** The Nov 23–28 `~14%` (`+13.5%` / `+13.6%`) long-prompt reading gain and five-day thermal trace were recorded inside a private `0.23.0` experimental runtime testbed that combined these Zen 5 AVX-512 VBMI/VNNI assembly, closed-loop NVMe shard pacing + `POSIX_FADV_DONTNEED`, and AMD `MONITORX`/`MWAITX` patches with ~`100K` lines of another developer's unpublished experimental runtime changes, compared against `0.4.0`. For this public repository, strictly the standalone kernel and runtime patch set (`~1,300` added kernel/runtime C++/ASM lines; `~2,300` added lines total including tests, reference configs, and ISA-guard tooling) was ported onto clean upstream `Niko1221/Strata` `v0.2.15` (`c77572806996349b49995e4f98d41b5294d36a21`). This exact `v0.2.15` tree is CPU-verified (`148` of `154` `cpu-check-native` CTest targets pass on Linux x86-64 Zen 5, `6` skip — `2` pack-dependent targets requiring local `pack/full/experts.bin`: `expert_parity` and `pool_test`; `3` trellis targets requiring an optional trellis-enabled `ggml` fork: `native_hadamard_test`, `tq_cpu_parity`, `tq_cpu_parity_avx2`; and `1` Windows-only target: `io_priority_test` — and `0` fail with `--timeout 300` or standalone `routed_stream_test` rerun, as `routed_stream_test` can exceed the preset's `120 s` default timeout under parallel CPU load; `0.000 ULP` bit parity, `0` ISA-guard violations, and offline `cuda-compile` for `sm_86;120`; `pool_stress` exercises `ExpertPool` dispatch with `AMD MONITORX/MWAITX hardware park active (24000 cycles)` on Zen 5, whereas `pool_test` is one of the `6` skipped pack-dependent targets and no standalone power/C-state hardware counter test is claimed for `MWAITX`) and has not yet been benchmarked end-to-end on GPU in isolation.

---

## 4. Deterministic Kernel & Guard Verification Commands

```bash
# 1. Build and run all CPU unit, parity, stress, and ISA-guard checks
cmake --preset cpu-check-native
cmake --build --preset cpu-check-native
# --timeout 300 prevents routed_stream_test from exceeding the preset's 120 s timeout under parallel CPU load
ctest --preset cpu-check-native --timeout 300 --output-on-failure

# 2. Verify 0.000 ULP Zen 5 assembly + 2-plane VBMI parity and fallback switches
./build/cpu-check-native/zen5_iq_gu_parity_test
STRATA_NO_ZEN5_ASM=1 ./build/cpu-check-native/zen5_iq_gu_parity_test
STRATA_NO_IQ512_VBMI=1 ./build/cpu-check-native/zen5_iq_gu_parity_test

# 3. Verify synthetic /sys/class/hwmon NVMe hysteresis and ELF ISA guard (no new static ctors; 0 ISA-guard violations)
./build/cpu-check-native/nvme_pacer_hysteresis_test
python3 tools/check_isa_guard.py build/cpu-check-native/libstrata_kernels_cpu.a
```
