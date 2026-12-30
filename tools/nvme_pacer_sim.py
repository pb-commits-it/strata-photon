#!/usr/bin/env python3
"""Offline operator simulator for Strata Photon's cold GGUF NVMe shard pacer.

Implements the exact 3-state `NvmePacerFsm` (`FullSpeed` -> `Paused` -> `PacedFallback` ->
`FullSpeed`) from `include/strata/core/nvme_pacer.hpp`, simulates multi-reader cold arena
loads across synthetic thermal profiles, and replays preserved `runtime-telemetry-*.jsonl`
logs against both the cold-load pacer and runtime guard thresholds.

All simulator outputs are explicitly labeled as synthetic models — not hardware measurements.
Python 3.10+ standard library only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

# Mirror constants from include/strata/core/nvme_pacer.hpp verbatim.
DEFAULT_ARENA_MAX_NVME_C = 67.5
ARENA_NVME_HYSTERESIS_C = 1.5
DEFAULT_ARENA_MAX_PAUSE_SEC = 15.0
DEFAULT_PACED_FALLBACK_SLEEP_MS = 25

# Grounded cold-load geometry defaults from the codebase:
#   - 46.84 GiB expert arena (benchmarks/RESULTS.md:4, docs/DGX_SPARK_LINUX.md:76)
#   - 48 layers x 3 roles (gate/up/down) x (512 / 16) chunks = 4608 chunks (~10.41 MiB/chunk)
#     (include/strata/core/geometry.hpp:25,:53; src/core/expert_source.cpp:5898,:5910)
#   - 1.03 GiB/s published arena load rate (benchmarks/RESULTS.md:35)
#   - 6 reader threads default (src/program/generate.cpp:8292; use --readers 16 for the
#     unbuffered queue path at src/core/expert_source.cpp:6289)
DEFAULT_ARENA_GIB = 46.84
DEFAULT_LAYERS = 48
DEFAULT_EXPERTS_PER_LAYER = 512
DEFAULT_EXPERTS_PER_CHUNK = 16
ROLES_PER_LAYER = 3
DEFAULT_UNTHROTTLED_GIBS = 1.03
DEFAULT_READERS = 6

# Runtime guard defaults from configs/nvme-thermal-guard.example.py:62-65.
DEFAULT_RUNTIME_NVME_PACE_C = 80.0
DEFAULT_RUNTIME_NVME_STOP_C = 84.0
DEFAULT_RUNTIME_CPU_STOP_C = 88.0
DEFAULT_RUNTIME_MIN_MEM_MIB = 2048.0

SYNTHETIC_MODEL_KIND = "synthetic_model_not_a_measurement"
SYNTHETIC_DISCLAIMER = "Synthetic model — not a hardware measurement"


def next_nvme_pause_state(
    currently_paused: bool,
    cur_c: float,
    max_c: float,
    hysteresis_c: float = ARENA_NVME_HYSTERESIS_C,
) -> bool:
    """Exact mirror of strata::core::next_nvme_pause_state."""
    if max_c <= 0.0 or cur_c < 0.0:
        return False
    if not currently_paused and cur_c >= max_c:
        return True
    if currently_paused and cur_c <= max_c - hysteresis_c:
        return False
    return currently_paused


class NvmePacerMode(str, Enum):
    FULL_SPEED = "FullSpeed"
    PAUSED = "Paused"
    PACED_FALLBACK = "PacedFallback"


@dataclass(frozen=True)
class NvmePacerConfig:
    max_c: float = DEFAULT_ARENA_MAX_NVME_C
    hysteresis_c: float = ARENA_NVME_HYSTERESIS_C
    max_pause_ms: int = int(round(DEFAULT_ARENA_MAX_PAUSE_SEC * 1000))
    fallback_sleep_ms: int = DEFAULT_PACED_FALLBACK_SLEEP_MS


@dataclass(frozen=True)
class NvmePacerStepResult:
    prev_mode: NvmePacerMode
    next_mode: NvmePacerMode
    paused_elapsed_ms: int = 0
    entered_pause: bool = False
    entered_fallback_direct: bool = False
    expired_to_fallback: bool = False
    resumed_full_speed: bool = False


class NvmePacerFsm:
    """Exact Python mirror of strata::core::NvmePacerFsm."""

    def __init__(self, cfg: NvmePacerConfig | None = None) -> None:
        raw = cfg or NvmePacerConfig()
        fb = raw.fallback_sleep_ms if raw.fallback_sleep_ms > 0 else DEFAULT_PACED_FALLBACK_SLEEP_MS
        self.cfg = NvmePacerConfig(
            max_c=raw.max_c,
            hysteresis_c=raw.hysteresis_c,
            max_pause_ms=raw.max_pause_ms,
            fallback_sleep_ms=fb,
        )
        self.mode: NvmePacerMode = NvmePacerMode.FULL_SPEED
        self.pause_started_ms: int = 0

    @property
    def paused(self) -> bool:
        return self.mode == NvmePacerMode.PAUSED

    @property
    def paced_fallback(self) -> bool:
        return self.mode == NvmePacerMode.PACED_FALLBACK

    def effective_chunk_sleep_ms(self, configured_sleep_ms: int) -> int:
        if configured_sleep_ms > 0:
            return configured_sleep_ms
        return self.cfg.fallback_sleep_ms if self.mode == NvmePacerMode.PACED_FALLBACK else 0

    def reset(self) -> None:
        self.mode = NvmePacerMode.FULL_SPEED
        self.pause_started_ms = 0

    def step(self, cur_c: float, now_ms: int) -> NvmePacerStepResult:
        prev = self.mode
        was_throttled = self.mode != NvmePacerMode.FULL_SPEED
        want_throttled = next_nvme_pause_state(was_throttled, cur_c, self.cfg.max_c, self.cfg.hysteresis_c)

        paused_elapsed = 0
        entered_pause = False
        entered_fallback_direct = False
        expired_to_fallback = False
        resumed_full_speed = False

        if not was_throttled and want_throttled:
            if self.cfg.max_pause_ms > 0:
                self.mode = NvmePacerMode.PAUSED
                self.pause_started_ms = now_ms
                entered_pause = True
            else:
                self.mode = NvmePacerMode.PACED_FALLBACK
                entered_fallback_direct = True
        elif self.mode == NvmePacerMode.PAUSED and want_throttled:
            paused_elapsed = now_ms - self.pause_started_ms
            if paused_elapsed >= self.cfg.max_pause_ms:
                self.mode = NvmePacerMode.PACED_FALLBACK
                expired_to_fallback = True
        elif was_throttled and not want_throttled:
            self.mode = NvmePacerMode.FULL_SPEED
            resumed_full_speed = True

        return NvmePacerStepResult(
            prev_mode=prev,
            next_mode=self.mode,
            paused_elapsed_ms=paused_elapsed,
            entered_pause=entered_pause,
            entered_fallback_direct=entered_fallback_direct,
            expired_to_fallback=expired_to_fallback,
            resumed_full_speed=resumed_full_speed,
        )

    def expire_if_due(self, now_ms: int) -> bool:
        if self.mode != NvmePacerMode.PAUSED:
            return False
        if (now_ms - self.pause_started_ms) < self.cfg.max_pause_ms:
            return False
        self.mode = NvmePacerMode.PACED_FALLBACK
        return True


def _synthetic_temp_c(profile: str, t_s: float) -> float:
    if profile == "cool":
        return 58.0
    if profile == "spike":
        if t_s < 10.0:
            return 61.0 + 0.5 * t_s
        if t_s < 18.0:
            return 71.0
        return 64.0
    if profile == "sawtooth":
        # 24 s cycle: 12 s ramp 64.0 -> 71.0 C, 12 s cool 71.0 -> 64.0 C.
        phase = t_s % 24.0
        if phase < 12.0:
            return 64.0 + (7.0 * phase / 12.0)
        return 71.0 - (7.0 * (phase - 12.0) / 12.0)
    if profile == "ambient-hot":
        return 72.5 + 1.0 * math.sin(t_s / 15.0)
    raise ValueError(f"unknown synthetic profile: {profile}")


def _nearest_rank(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return s[idx]


def simulate_cold_load(
    *,
    profile: str = "ambient-hot",
    arena_gib: float = DEFAULT_ARENA_GIB,
    layers: int = DEFAULT_LAYERS,
    experts_per_layer: int = DEFAULT_EXPERTS_PER_LAYER,
    experts_per_chunk: int = DEFAULT_EXPERTS_PER_CHUNK,
    chunk_mib: float | None = None,
    unthrottled_gibs: float = DEFAULT_UNTHROTTLED_GIBS,
    readers: int = DEFAULT_READERS,
    max_c: float = DEFAULT_ARENA_MAX_NVME_C,
    hysteresis_c: float = ARENA_NVME_HYSTERESIS_C,
    max_pause_sec: float = DEFAULT_ARENA_MAX_PAUSE_SEC,
    fallback_sleep_ms: int = DEFAULT_PACED_FALLBACK_SLEEP_MS,
    configured_sleep_ms: int = 0,
    poll_interval_ms: int = 500,
    rc_ambient_c: float = 55.0,
    rc_initial_c: float = 58.0,
    rc_heat_c_per_gib: float = 0.55,
    rc_cool_rate_per_s: float = 0.04,
) -> dict[str, Any]:
    """Discrete-event multi-reader simulation of cold GGUF shard loading under NvmePacerFsm.

    Models `readers` concurrent workers sharing aggregate drive bandwidth `unthrottled_gibs`,
    while each worker independently checks `wait_until_cool()` before each chunk and sleeps
    `effective_chunk_sleep_ms(configured_sleep_ms)` after completing each chunk.
    """
    if arena_gib <= 0.0:
        raise ValueError("arena_gib must be > 0")
    if unthrottled_gibs <= 0.0:
        raise ValueError("unthrottled_gibs must be > 0")
    if readers < 1:
        raise ValueError("readers must be >= 1")
    if layers < 1 or experts_per_layer < 1 or experts_per_chunk < 1:
        raise ValueError("geometry counts must be >= 1")
    if poll_interval_ms < 1:
        raise ValueError("poll_interval_ms must be >= 1")

    if chunk_mib is not None:
        if chunk_mib <= 0.0:
            raise ValueError("chunk_mib must be > 0")
        chunks_total = max(1, int(math.ceil((arena_gib * 1024.0) / chunk_mib)))
        eff_chunk_mib = chunk_mib
    else:
        chunks_per_role = int(math.ceil(experts_per_layer / experts_per_chunk))
        chunks_total = layers * ROLES_PER_LAYER * chunks_per_role
        eff_chunk_mib = (arena_gib * 1024.0) / chunks_total

    chunk_gib = eff_chunk_mib / 1024.0
    cfg = NvmePacerConfig(
        max_c=max_c,
        hysteresis_c=hysteresis_c,
        max_pause_ms=int(round(max_pause_sec * 1000.0)),
        fallback_sleep_ms=fallback_sleep_ms,
    )
    fsm = NvmePacerFsm(cfg)

    # Worker states:
    #   "idle"     -> ready to claim next chunk (waits if fsm.paused)
    #   "reading"  -> remaining_gib > 0.0
    #   "sleeping" -> wake_s > now_s
    #   "done"     -> no chunks remain
    w_state = ["idle"] * readers
    w_rem_gib = [0.0] * readers
    w_wake_s = [0.0] * readers

    chunks_dispatched = 0
    chunks_completed = 0
    gib_read = 0.0
    now_s = 0.0
    poll_step_s = poll_interval_ms / 1000.0
    next_poll_s = 0.0

    rc_temp_c = rc_initial_c
    cur_temp_c = rc_initial_c if profile == "rc" else _synthetic_temp_c(profile, 0.0)
    peak_temp_c = cur_temp_c
    min_temp_c = cur_temp_c

    pause_events = 0
    fallback_entries = 0
    fallback_direct_entries = 0
    resumes = 0
    paused_time_s = 0.0
    fallback_time_s = 0.0
    full_speed_time_s = 0.0
    sleep_time_worker_s = 0.0
    chunks_in_fallback = 0

    # Safety cap against pathological inputs (e.g., gigantic sleep) without truncating realistic loads.
    max_events = max(1_000_000, chunks_total * 20)
    events = 0

    def assign_idle_workers() -> None:
        nonlocal chunks_dispatched
        if fsm.paused:
            return
        for i in range(readers):
            if w_state[i] == "idle":
                if chunks_dispatched < chunks_total:
                    rem_arena = max(0.0, arena_gib - chunks_dispatched * chunk_gib)
                    w_rem_gib[i] = min(chunk_gib, rem_arena) if rem_arena > 1e-12 else chunk_gib
                    chunks_dispatched += 1
                    w_state[i] = "reading"
                else:
                    w_state[i] = "done"

    def do_poll(t_s: float) -> None:
        nonlocal cur_temp_c, peak_temp_c, min_temp_c
        nonlocal pause_events, fallback_entries, fallback_direct_entries, resumes
        if profile != "rc":
            cur_temp_c = _synthetic_temp_c(profile, t_s)
        else:
            cur_temp_c = rc_temp_c
        peak_temp_c = max(peak_temp_c, cur_temp_c)
        min_temp_c = min(min_temp_c, cur_temp_c)
        sr = fsm.step(cur_temp_c, int(round(t_s * 1000.0)))
        if sr.entered_pause:
            pause_events += 1
        if sr.entered_fallback_direct:
            fallback_entries += 1
            fallback_direct_entries += 1
        if sr.expired_to_fallback:
            fallback_entries += 1
        if sr.resumed_full_speed:
            resumes += 1

    # Initial poll at t=0.0 matching background thread startup.
    do_poll(0.0)
    next_poll_s = poll_step_s
    assign_idle_workers()

    while chunks_completed < chunks_total and events < max_events:
        events += 1
        active_readers = [i for i in range(readers) if w_state[i] == "reading"]
        sleeping_readers = [i for i in range(readers) if w_state[i] == "sleeping"]

        # Candidate next event times:
        dt_candidates: list[float] = [max(0.0, next_poll_s - now_s)]

        # If paused, check exact pause expiry timestamp (models wait_until_cool's expire_if_due).
        if fsm.paused and cfg.max_pause_ms > 0:
            expire_s = (fsm.pause_started_ms + cfg.max_pause_ms) / 1000.0
            dt_candidates.append(max(0.0, expire_s - now_s))

        if active_readers:
            per_reader_gibs = unthrottled_gibs / len(active_readers)
            min_rem = min(w_rem_gib[i] for i in active_readers)
            dt_candidates.append(min_rem / per_reader_gibs)

        if sleeping_readers:
            min_wake = min(w_wake_s[i] for i in sleeping_readers)
            dt_candidates.append(max(0.0, min_wake - now_s))

        dt = min(dt_candidates)
        if dt < 0.0:
            dt = 0.0

        # Advance time & accumulate mode/I/O/thermal state over dt.
        if dt > 0.0:
            if fsm.mode == NvmePacerMode.PAUSED:
                paused_time_s += dt
            elif fsm.mode == NvmePacerMode.PACED_FALLBACK:
                fallback_time_s += dt
            else:
                full_speed_time_s += dt

            d_gib_total = 0.0
            if active_readers:
                per_reader_gibs = unthrottled_gibs / len(active_readers)
                delta_each = per_reader_gibs * dt
                for i in active_readers:
                    d_gib = min(w_rem_gib[i], delta_each)
                    w_rem_gib[i] = max(0.0, w_rem_gib[i] - delta_each)
                    d_gib_total += d_gib
                gib_read += d_gib_total

            if profile == "rc":
                rc_temp_c = rc_temp_c + rc_heat_c_per_gib * d_gib_total - rc_cool_rate_per_s * (rc_temp_c - rc_ambient_c) * dt
                cur_temp_c = rc_temp_c
                peak_temp_c = max(peak_temp_c, cur_temp_c)
                min_temp_c = min(min_temp_c, cur_temp_c)

            now_s += dt

        # Process pause expiry if due before assigning workers.
        if fsm.paused and fsm.expire_if_due(int(round(now_s * 1000.0))):
            fallback_entries += 1

        # Process periodic monitor poll if due.
        if now_s + 1e-9 >= next_poll_s:
            do_poll(now_s)
            next_poll_s = now_s + poll_step_s

        # Complete any finished reads.
        for i in range(readers):
            if w_state[i] == "reading" and w_rem_gib[i] <= 1e-12:
                chunks_completed += 1
                if fsm.paced_fallback:
                    chunks_in_fallback += 1
                sleep_ms = fsm.effective_chunk_sleep_ms(configured_sleep_ms)
                if sleep_ms > 0 and chunks_dispatched < chunks_total:
                    w_state[i] = "sleeping"
                    w_wake_s[i] = now_s + (sleep_ms / 1000.0)
                    sleep_time_worker_s += sleep_ms / 1000.0
                else:
                    w_state[i] = "idle"

        # Wake sleeping workers whose sleep has elapsed.
        for i in range(readers):
            if w_state[i] == "sleeping" and now_s + 1e-9 >= w_wake_s[i]:
                w_state[i] = "idle"

        assign_idle_workers()

    eff_gibs = (arena_gib / now_s) if now_s > 0.0 else 0.0
    result: dict[str, Any] = {
        "model_kind": SYNTHETIC_MODEL_KIND,
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "profile": profile,
        "geometry": {
            "arena_gib": round(arena_gib, 4),
            "layers": layers,
            "roles_per_layer": ROLES_PER_LAYER,
            "experts_per_layer": experts_per_layer,
            "experts_per_chunk": experts_per_chunk,
            "chunks_total": chunks_total,
            "chunk_mib": round(eff_chunk_mib, 4),
            "readers": readers,
            "unthrottled_gibs": round(unthrottled_gibs, 4),
        },
        "pacer_config": {
            "max_c": cfg.max_c,
            "hysteresis_c": cfg.hysteresis_c,
            "max_pause_ms": cfg.max_pause_ms,
            "fallback_sleep_ms": cfg.fallback_sleep_ms,
            "configured_sleep_ms": configured_sleep_ms,
            "poll_interval_ms": poll_interval_ms,
        },
        "timing": {
            "total_duration_s": round(now_s, 3),
            "unthrottled_ideal_s": round(arena_gib / unthrottled_gibs, 3),
            "effective_gibs": round(eff_gibs, 4),
            "chunks_completed": chunks_completed,
            "chunks_in_fallback": chunks_in_fallback,
            "worker_sleep_total_s": round(sleep_time_worker_s, 3),
        },
        "pacer_summary": {
            "pause_events": pause_events,
            "fallback_entries": fallback_entries,
            "fallback_direct_entries": fallback_direct_entries,
            "resumes": resumes,
            "paused_time_s": round(paused_time_s, 3),
            "fallback_time_s": round(fallback_time_s, 3),
            "full_speed_time_s": round(full_speed_time_s, 3),
            "min_temp_c": round(min_temp_c, 2),
            "peak_temp_c": round(peak_temp_c, 2),
            "final_mode": fsm.mode.value,
        },
    }
    if profile == "rc":
        result["rc_parameters"] = {
            "note": "User-configurable illustrative synthetic thermal parameters — not measured drive constants",
            "ambient_c": rc_ambient_c,
            "initial_c": rc_initial_c,
            "heat_c_per_gib": rc_heat_c_per_gib,
            "cool_rate_per_s": rc_cool_rate_per_s,
        }
    return result


def replay_telemetry_jsonl(
    path: Path,
    *,
    pacer_cfg: NvmePacerConfig,
    nvme_pace_c: float = DEFAULT_RUNTIME_NVME_PACE_C,
    nvme_stop_c: float = DEFAULT_RUNTIME_NVME_STOP_C,
    cpu_stop_c: float = DEFAULT_RUNTIME_CPU_STOP_C,
    min_mem_mib: float = DEFAULT_RUNTIME_MIN_MEM_MIB,
) -> dict[str, Any]:
    """Replay numeric runtime-telemetry-*.jsonl samples against NvmePacerFsm and runtime guard thresholds."""
    fsm = NvmePacerFsm(pacer_cfg)
    valid_rows = 0
    skipped_lines = 0
    nvme_samples: list[float] = []
    cpu_samples: list[float] = []
    mem_samples: list[float] = []

    pacer_pause_events = 0
    pacer_fallback_entries = 0
    pacer_resumes = 0

    pacing_active = False
    soft_pace_entries = 0
    soft_pace_clears = 0
    nvme_hard_stops = 0
    cpu_hard_stops = 0
    low_mem_stops = 0

    t0_s: float | None = None
    last_t_ms = 0

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            skipped_lines += 1
            continue
        if not isinstance(row, dict):
            skipped_lines += 1
            continue
        valid_rows += 1

        raw_time = row.get("time")
        if isinstance(raw_time, (int, float)):
            if t0_s is None:
                t0_s = float(raw_time)
            now_ms = int(round((float(raw_time) - t0_s) * 1000.0))
            last_t_ms = max(last_t_ms, now_ms)
        else:
            last_t_ms += 3000
            now_ms = last_t_ms

        raw_nvme = row.get("nvme_c")
        nvme_c = float(raw_nvme) if isinstance(raw_nvme, (int, float)) else -1.0
        if nvme_c >= 0.0:
            nvme_samples.append(nvme_c)

        raw_cpu = row.get("cpu_c")
        cpu_c = float(raw_cpu) if isinstance(raw_cpu, (int, float)) else -1.0
        if cpu_c >= 0.0:
            cpu_samples.append(cpu_c)

        raw_mem = row.get("mem_avail_mib")
        mem_mib = float(raw_mem) if isinstance(raw_mem, (int, float)) else -1.0
        if mem_mib >= 0.0:
            mem_samples.append(mem_mib)

        # 1. Cold-load pacer FSM evaluation on this sample.
        sr = fsm.step(nvme_c, now_ms)
        if sr.entered_pause:
            pacer_pause_events += 1
        if sr.entered_fallback_direct or sr.expired_to_fallback:
            pacer_fallback_entries += 1
        if sr.resumed_full_speed:
            pacer_resumes += 1

        # 2. Runtime guard evaluation matching configs/nvme-thermal-guard.example.py:77-88.
        if nvme_c >= 0.0:
            if not pacing_active and nvme_c >= nvme_pace_c:
                pacing_active = True
                soft_pace_entries += 1
            elif pacing_active and nvme_c <= (nvme_pace_c - ARENA_NVME_HYSTERESIS_C):
                pacing_active = False
                soft_pace_clears += 1

        if nvme_c >= nvme_stop_c:
            nvme_hard_stops += 1
        if cpu_c >= cpu_stop_c:
            cpu_hard_stops += 1
        if 0.0 <= mem_mib < min_mem_mib:
            low_mem_stops += 1

    return {
        "model_kind": SYNTHETIC_MODEL_KIND,
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "telemetry_replay": {
            "valid_rows": valid_rows,
            "skipped_lines": skipped_lines,
            "nvme_c_stats": {
                "count": len(nvme_samples),
                "min": round(min(nvme_samples), 2) if nvme_samples else None,
                "median": round(_nearest_rank(nvme_samples, 0.5) or 0.0, 2) if nvme_samples else None,
                "p95": round(_nearest_rank(nvme_samples, 0.95) or 0.0, 2) if nvme_samples else None,
                "max": round(max(nvme_samples), 2) if nvme_samples else None,
            },
            "cpu_c_stats": {
                "count": len(cpu_samples),
                "min": round(min(cpu_samples), 2) if cpu_samples else None,
                "max": round(max(cpu_samples), 2) if cpu_samples else None,
            },
            "mem_avail_mib_min": round(min(mem_samples), 1) if mem_samples else None,
            "pacer": {
                "max_c": pacer_cfg.max_c,
                "hysteresis_c": pacer_cfg.hysteresis_c,
                "max_pause_ms": pacer_cfg.max_pause_ms,
                "fallback_sleep_ms": pacer_cfg.fallback_sleep_ms,
                "pause_events": pacer_pause_events,
                "fallback_entries": pacer_fallback_entries,
                "resumes": pacer_resumes,
                "final_mode": fsm.mode.value,
            },
            "runtime_guard": {
                "thresholds": {
                    "nvme_pace_c": nvme_pace_c,
                    "nvme_stop_c": nvme_stop_c,
                    "cpu_stop_c": cpu_stop_c,
                    "min_mem_mib": min_mem_mib,
                },
                "soft_pace_entries": soft_pace_entries,
                "soft_pace_clears": soft_pace_clears,
                "nvme_hard_stops": nvme_hard_stops,
                "cpu_hard_stops": cpu_hard_stops,
                "low_mem_stops": low_mem_stops,
            },
        },
    }


def _format_text(data: dict[str, Any]) -> str:
    lines = [SYNTHETIC_DISCLAIMER]
    if "telemetry_replay" in data:
        tr = data["telemetry_replay"]
        p = tr["pacer"]
        rg = tr["runtime_guard"]
        lines.append(f"Telemetry replay: {tr['valid_rows']} rows ({tr['skipped_lines']} skipped)")
        lines.append(
            f"  NVMe C: min={tr['nvme_c_stats']['min']} med={tr['nvme_c_stats']['median']} "
            f"p95={tr['nvme_c_stats']['p95']} max={tr['nvme_c_stats']['max']}"
        )
        lines.append(
            f"  Cold-load pacer (cap={p['max_c']} C, max_pause={p['max_pause_ms']} ms): "
            f"pauses={p['pause_events']} fallback_entries={p['fallback_entries']} resumes={p['resumes']} final={p['final_mode']}"
        )
        lines.append(
            f"  Runtime guard: soft_pace={rg['soft_pace_entries']} nvme_stops={rg['nvme_hard_stops']} "
            f"cpu_stops={rg['cpu_hard_stops']} low_mem_stops={rg['low_mem_stops']}"
        )
        return "\n".join(lines)

    g = data["geometry"]
    t = data["timing"]
    ps = data["pacer_summary"]
    lines.append(
        f"Profile={data['profile']} | Arena={g['arena_gib']} GiB ({g['chunks_total']} chunks x {g['chunk_mib']:.2f} MiB, "
        f"readers={g['readers']}, unthrottled={g['unthrottled_gibs']} GiB/s)"
    )
    lines.append(
        f"  Duration={t['total_duration_s']:.3f} s (ideal={t['unthrottled_ideal_s']:.3f} s) | "
        f"Effective={t['effective_gibs']:.3f} GiB/s"
    )
    lines.append(
        f"  Pacer: pauses={ps['pause_events']} fallback_entries={ps['fallback_entries']} resumes={ps['resumes']} | "
        f"paused={ps['paused_time_s']:.3f} s fallback={ps['fallback_time_s']:.3f} s full_speed={ps['full_speed_time_s']:.3f} s"
    )
    lines.append(
        f"  Temp: min={ps['min_temp_c']:.2f} C peak={ps['peak_temp_c']:.2f} C final_mode={ps['final_mode']}"
    )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Synthetic cold-load NVMe pacer FSM & telemetry replay simulator (not a hardware measurement)."
    )
    ap.add_argument(
        "--profile",
        choices=("cool", "spike", "sawtooth", "ambient-hot", "rc"),
        default="ambient-hot",
        help="Synthetic NVMe thermal trace profile (default: ambient-hot)",
    )
    ap.add_argument("--telemetry-jsonl", type=Path, default=None, help="Replay numeric runtime-telemetry-*.jsonl file")
    ap.add_argument("--profile-json", type=Path, default=None, help="Load pacer & runtime-guard defaults from a launch profile JSON")
    ap.add_argument("--arena-gib", type=float, default=None, help=f"Expert arena size in GiB (default: {DEFAULT_ARENA_GIB})")
    ap.add_argument("--layers", type=int, default=DEFAULT_LAYERS, help=f"MoE layer count (default: {DEFAULT_LAYERS})")
    ap.add_argument(
        "--experts-per-layer",
        type=int,
        default=DEFAULT_EXPERTS_PER_LAYER,
        help=f"Experts per layer (default: {DEFAULT_EXPERTS_PER_LAYER})",
    )
    ap.add_argument(
        "--experts-per-chunk",
        type=int,
        default=DEFAULT_EXPERTS_PER_CHUNK,
        help=f"Experts per shard read chunk (default: {DEFAULT_EXPERTS_PER_CHUNK})",
    )
    ap.add_argument("--chunk-mib", type=float, default=None, help="Explicit chunk size override in MiB")
    ap.add_argument(
        "--unthrottled-gibs",
        type=float,
        default=DEFAULT_UNTHROTTLED_GIBS,
        help=f"Unthrottled aggregate drive read rate in GiB/s (default: {DEFAULT_UNTHROTTLED_GIBS})",
    )
    ap.add_argument(
        "--readers",
        type=int,
        default=DEFAULT_READERS,
        help=f"Concurrent reader threads (default: {DEFAULT_READERS}; use 16 for unbuffered queue path)",
    )
    ap.add_argument("--max-c", type=float, default=None, help=f"Cold-load pacer cap in C (default: {DEFAULT_ARENA_MAX_NVME_C})")
    ap.add_argument("--hysteresis-c", type=float, default=None, help=f"Schmitt deadband in C (default: {ARENA_NVME_HYSTERESIS_C})")
    ap.add_argument("--max-pause-sec", type=float, default=None, help=f"Max full-stop pause in s (default: {DEFAULT_ARENA_MAX_PAUSE_SEC})")
    ap.add_argument(
        "--fallback-sleep-ms",
        type=int,
        default=None,
        help=f"Fallback per-chunk sleep in ms (default: {DEFAULT_PACED_FALLBACK_SLEEP_MS})",
    )
    ap.add_argument("--chunk-sleep-ms", type=int, default=0, help="Configured STRATA_ARENA_CHUNK_SLEEP_MS override (default: 0)")
    ap.add_argument("--poll-interval-ms", type=int, default=500, help="Monitor poll interval in ms (default: 500)")
    # Illustrative RC model parameters (not measured drive constants):
    ap.add_argument("--rc-ambient-c", type=float, default=55.0, help="Illustrative RC ambient C (default: 55.0)")
    ap.add_argument("--rc-initial-c", type=float, default=58.0, help="Illustrative RC initial C (default: 58.0)")
    ap.add_argument("--rc-heat-c-per-gib", type=float, default=0.55, help="Illustrative RC heating C/GiB (default: 0.55)")
    ap.add_argument("--rc-cool-rate-per-s", type=float, default=0.04, help="Illustrative RC cooling 1/s (default: 0.04)")
    # Runtime guard thresholds for --telemetry-jsonl replay:
    ap.add_argument("--nvme-pace-c", type=float, default=None, help=f"Runtime guard NVMe soft-pace C (default: {DEFAULT_RUNTIME_NVME_PACE_C})")
    ap.add_argument("--nvme-stop-c", type=float, default=None, help=f"Runtime guard NVMe hard-stop C (default: {DEFAULT_RUNTIME_NVME_STOP_C})")
    ap.add_argument("--cpu-stop-c", type=float, default=None, help=f"Runtime guard CPU hard-stop C (default: {DEFAULT_RUNTIME_CPU_STOP_C})")
    ap.add_argument("--min-mem-mib", type=float, default=None, help=f"Runtime guard min MemAvailable MiB (default: {DEFAULT_RUNTIME_MIN_MEM_MIB})")
    ap.add_argument("--format", choices=("text", "json"), default="text", help="Output format (default: text)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    arena_gib = DEFAULT_ARENA_GIB
    max_c = DEFAULT_ARENA_MAX_NVME_C
    hysteresis_c = ARENA_NVME_HYSTERESIS_C
    max_pause_sec = DEFAULT_ARENA_MAX_PAUSE_SEC
    fallback_sleep_ms = DEFAULT_PACED_FALLBACK_SLEEP_MS
    nvme_pace_c = DEFAULT_RUNTIME_NVME_PACE_C
    nvme_stop_c = DEFAULT_RUNTIME_NVME_STOP_C
    cpu_stop_c = DEFAULT_RUNTIME_CPU_STOP_C
    min_mem_mib = DEFAULT_RUNTIME_MIN_MEM_MIB

    if args.profile_json is not None:
        raw_profile = json.loads(args.profile_json.read_text(encoding="utf-8"))
        model = raw_profile.get("model", {})
        if isinstance(model, dict) and isinstance(model.get("expert_arena_gib"), (int, float)):
            arena_gib = float(model["expert_arena_gib"])
        tg = raw_profile.get("thermal_guard", {})
        if isinstance(tg, dict):
            if isinstance(tg.get("arena_load_cap_c"), (int, float)):
                max_c = float(tg["arena_load_cap_c"])
            if isinstance(tg.get("arena_hysteresis_c"), (int, float)):
                hysteresis_c = float(tg["arena_hysteresis_c"])
            if isinstance(tg.get("arena_max_pause_sec"), (int, float)):
                max_pause_sec = float(tg["arena_max_pause_sec"])
            if isinstance(tg.get("arena_paced_fallback_ms"), int):
                fallback_sleep_ms = int(tg["arena_paced_fallback_ms"])
            if isinstance(tg.get("runtime_soft_pace_c"), (int, float)):
                nvme_pace_c = float(tg["runtime_soft_pace_c"])
            if isinstance(tg.get("runtime_hard_stop_c"), (int, float)):
                nvme_stop_c = float(tg["runtime_hard_stop_c"])
            if isinstance(tg.get("cpu_hard_stop_c"), (int, float)):
                cpu_stop_c = float(tg["cpu_hard_stop_c"])
            if isinstance(tg.get("min_mem_available_mib"), (int, float)):
                min_mem_mib = float(tg["min_mem_available_mib"])

    # Explicit CLI overrides take precedence over profile JSON defaults.
    if args.arena_gib is not None:
        arena_gib = args.arena_gib
    if args.max_c is not None:
        max_c = args.max_c
    if args.hysteresis_c is not None:
        hysteresis_c = args.hysteresis_c
    if args.max_pause_sec is not None:
        max_pause_sec = args.max_pause_sec
    if args.fallback_sleep_ms is not None:
        fallback_sleep_ms = args.fallback_sleep_ms
    if args.nvme_pace_c is not None:
        nvme_pace_c = args.nvme_pace_c
    if args.nvme_stop_c is not None:
        nvme_stop_c = args.nvme_stop_c
    if args.cpu_stop_c is not None:
        cpu_stop_c = args.cpu_stop_c
    if args.min_mem_mib is not None:
        min_mem_mib = args.min_mem_mib

    if args.telemetry_jsonl is not None:
        if not args.telemetry_jsonl.is_file():
            print(f"error: telemetry file not found: {args.telemetry_jsonl}", file=sys.stderr)
            return 2
        cfg = NvmePacerConfig(
            max_c=max_c,
            hysteresis_c=hysteresis_c,
            max_pause_ms=int(round(max_pause_sec * 1000.0)),
            fallback_sleep_ms=fallback_sleep_ms,
        )
        out = replay_telemetry_jsonl(
            args.telemetry_jsonl,
            pacer_cfg=cfg,
            nvme_pace_c=nvme_pace_c,
            nvme_stop_c=nvme_stop_c,
            cpu_stop_c=cpu_stop_c,
            min_mem_mib=min_mem_mib,
        )
    else:
        out = simulate_cold_load(
            profile=args.profile,
            arena_gib=arena_gib,
            layers=args.layers,
            experts_per_layer=args.experts_per_layer,
            experts_per_chunk=args.experts_per_chunk,
            chunk_mib=args.chunk_mib,
            unthrottled_gibs=args.unthrottled_gibs,
            readers=args.readers,
            max_c=max_c,
            hysteresis_c=hysteresis_c,
            max_pause_sec=max_pause_sec,
            fallback_sleep_ms=fallback_sleep_ms,
            configured_sleep_ms=args.chunk_sleep_ms,
            poll_interval_ms=args.poll_interval_ms,
            rc_ambient_c=args.rc_ambient_c,
            rc_initial_c=args.rc_initial_c,
            rc_heat_c_per_gib=args.rc_heat_c_per_gib,
            rc_cool_rate_per_s=args.rc_cool_rate_per_s,
        )

    if args.format == "json":
        print(json.dumps(out, indent=2))
    else:
        print(_format_text(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
