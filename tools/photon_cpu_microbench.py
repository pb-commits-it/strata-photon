#!/usr/bin/env python3
"""Cross-platform interleaved A/B CPU throughput & Linux thermal-governor micro-bench harness.

Drives Strata's pure-CPU benchmark binaries (`kq_cpu_bench` and optionally `quant_bench`)
with deterministic cyclic arm rotation to cancel linear thermal drift, records host CPU
frequency governor and hwmon temperatures (gracefully `null`/`unavailable` on Windows,
macOS, or restricted containers), redacts personal home directories and omits hostname/
username from all emitted reports, and keeps real measurements strictly separated from
optional synthetic pacer simulation (`--include-pacer-sim`, OFF by default).

Python 3.10+ standard library only. Zero network I/O.
"""
from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import platform
import re
import shlex
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_ARMS: tuple[tuple[str, dict[str, str]], ...] = (
    ("zen5_asm", {}),
    ("avx512_vbmi_cpp", {"STRATA_NO_ZEN5_ASM": "1"}),
    ("avx512_no_vbmi", {"STRATA_NO_ZEN5_ASM": "1", "STRATA_NO_IQ512_VBMI": "1"}),
    ("avx2_forced", {"STRATA_FORCE_ISA": "avx2"}),
)

# Default pairs: /iq4_nl is a representative down-projection default because the served model's
# down-projection format is not documented in the repository; --part defaults to `gu` (Gate+Up).
DEFAULT_PAIRS = "iq3_s/iq4_nl,iq2_s/iq4_nl,iq3_xxs/iq4_nl"
QUANT_BENCH_TYPES = ("iq3_s", "iq2_s", "iq3_xxs", "iq4_nl")
QUANT_BENCH_ARITHS = ("avx2", "generic")

_KQ_PAIR_RE = re.compile(r"^([A-Za-z0-9_]+/[A-Za-z0-9_]+):\s+\d+\s+experts\s+of\b")
_KQ_LINE_RE = re.compile(
    r"nt\s+(\d+)\s+threads\s+(\d+):\s+([\d.]+)\s+GB/s of weights\s+\(([\d.]+)\s+ms per expert per thread\)"
)
_QB_LINE_RE = re.compile(
    r"^\s*([A-Za-z0-9_]+)\s+(\S+)\s+(\S+)\s+DRAM\s+([\d.]+)\s+GB/s\s+L2\s+([\d.]+)\s+GB/s"
)

BUILD_INSTRUCTIONS = (
    "cmake --preset cpu-check-native && "
    "cmake --build --preset cpu-check-native --target kq_cpu_bench quant_bench"
)


# ------------------------------------------------------------------------------
# Parsers & statistics
# ------------------------------------------------------------------------------


def parse_kq_cpu_bench_output(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cur_pair: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        mp = _KQ_PAIR_RE.match(line)
        if mp:
            cur_pair = mp.group(1)
            continue
        ml = _KQ_LINE_RE.search(raw)
        if ml and cur_pair is not None:
            rows.append(
                {
                    "pair": cur_pair,
                    "nt": int(ml.group(1)),
                    "threads": int(ml.group(2)),
                    "gbs": float(ml.group(3)),
                    "ms_per_expert": float(ml.group(4)),
                }
            )
    return rows


def parse_quant_bench_output(text: str, arith: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in text.splitlines():
        m = _QB_LINE_RE.match(raw)
        if m:
            rows.append(
                {
                    "arith": arith,
                    "type": m.group(1),
                    "kernel": m.group(2),
                    "isa": m.group(3),
                    "dram_gbs": float(m.group(4)),
                    "l2_gbs": float(m.group(5)),
                }
            )
    return rows


def summarize_samples(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "min": None, "max": None, "iqr": None, "cv_pct": None}
    xs = sorted(float(v) for v in values)
    n = len(xs)
    med = statistics.median(xs)
    mean = sum(xs) / n
    q1 = xs[n // 4]
    q3 = xs[(3 * n) // 4] if n > 1 else xs[0]
    if n >= 2:
        stdev = statistics.stdev(xs)
        cv = (100.0 * stdev / mean) if mean != 0.0 else 0.0
    else:
        cv = 0.0
    return {
        "n": n,
        "median": round(med, 4),
        "min": round(xs[0], 4),
        "max": round(xs[-1], 4),
        "iqr": round(q3 - q1, 4),
        "cv_pct": round(cv, 3),
    }


def rotated_arms(
    arms: list[tuple[str, dict[str, str]]], round_idx: int
) -> list[tuple[str, dict[str, str]]]:
    """Deterministic cyclic rotation `arms[r % len:] + arms[:r % len]` canceling linear thermal drift."""
    if not arms:
        return []
    shift = round_idx % len(arms)
    return list(arms[shift:]) + list(arms[:shift])


# ------------------------------------------------------------------------------
# Host Linux sysfs / proc telemetry sampling (graceful fallback on non-Linux)
# ------------------------------------------------------------------------------


def _read_hwmon_temp_c(hwmon_root: Path, sensor_names: set[str], prefer_temp1: bool = False) -> float | None:
    if not hwmon_root.is_dir():
        return None
    best: float | None = None
    try:
        entries = sorted(hwmon_root.iterdir())
    except OSError:
        return None
    for entry in entries:
        try:
            name = (entry / "name").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if name not in sensor_names:
            continue
        if prefer_temp1:
            t1 = entry / "temp1_input"
            if t1.is_file():
                try:
                    c = int(t1.read_text(encoding="utf-8").strip()) / 1000.0
                    best = c if best is None else max(best, c)
                    continue
                except (OSError, ValueError):
                    pass
        try:
            attrs = sorted(entry.iterdir())
        except OSError:
            continue
        for attr in attrs:
            fn = attr.name
            if fn.startswith("temp") and fn.endswith("_input"):
                try:
                    c = int(attr.read_text(encoding="utf-8").strip()) / 1000.0
                except (OSError, ValueError):
                    continue
                best = c if best is None else max(best, c)
    return round(best, 2) if best is not None else None


def sample_host_telemetry(
    *,
    sysfs_root: Path = Path("/sys"),
    meminfo_path: Path = Path("/proc/meminfo"),
) -> dict[str, Any]:
    governors: set[str] = set()
    freqs_mhz: list[float] = []
    cpu_dir = sysfs_root / "devices" / "system" / "cpu"
    if cpu_dir.is_dir():
        try:
            for entry in sorted(cpu_dir.iterdir()):
                if not re.match(r"^cpu\d+$", entry.name):
                    continue
                cpufreq = entry / "cpufreq"
                if not cpufreq.is_dir():
                    continue
                try:
                    gov = (cpufreq / "scaling_governor").read_text(encoding="utf-8").strip()
                    if gov:
                        governors.add(gov)
                except OSError:
                    pass
                try:
                    khz = int((cpufreq / "scaling_cur_freq").read_text(encoding="utf-8").strip())
                    freqs_mhz.append(khz / 1000.0)
                except (OSError, ValueError):
                    pass
        except OSError:
            pass

    hwmon_root = sysfs_root / "class" / "hwmon"
    cpu_c = _read_hwmon_temp_c(hwmon_root, {"k10temp", "coretemp", "zenpower"}, prefer_temp1=False)
    nvme_c = _read_hwmon_temp_c(hwmon_root, {"nvme"}, prefer_temp1=True)

    mem_avail_mib: float | None = None
    if meminfo_path.is_file():
        try:
            for line in meminfo_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        mem_avail_mib = round(int(parts[1]) / 1024.0, 1)
                        break
        except (OSError, ValueError):
            pass

    return {
        "governors": sorted(governors),
        "cur_freq_mhz_median": round(statistics.median(freqs_mhz), 1) if freqs_mhz else None,
        "cpu_c": cpu_c,
        "nvme_c": nvme_c,
        "mem_avail_mib": mem_avail_mib,
    }


# ------------------------------------------------------------------------------
# Privacy redaction & binary resolution
# ------------------------------------------------------------------------------


def redact_text(s: str, *, repo_root: Path = ROOT) -> str:
    """Relativize repo root and user home directory; strip hostname and username fragments."""
    out = s
    repo_str = str(repo_root.resolve())
    home_str = str(Path.home().resolve())
    if repo_str:
        out = out.replace(repo_str, "<repo>")
    if home_str:
        out = out.replace(home_str, "~")
    hostname = platform.node()
    if hostname and len(hostname) > 2:
        out = out.replace(hostname, "<host>")
    try:
        user = getpass.getuser()
    except Exception:
        user = ""
    if user and len(user) > 2 and user.lower() not in ("root", "user"):
        out = out.replace(f"/{user}/", "/<user>/")
        out = out.replace(f"\\{user}\\", "\\<user>\\")
    return out


def redact_cmd(cmd: list[str], *, repo_root: Path = ROOT) -> list[str]:
    return [redact_text(tok, repo_root=repo_root) for tok in cmd]


def resolve_binary(build_dir: Path, name: str) -> Path | None:
    candidates = [build_dir / name, build_dir / f"{name}.exe"]
    if os.name == "nt":
        candidates.reverse()
    for c in candidates:
        if c.is_file():
            return c
    return None


def _git_short_sha(repo_root: Path = ROOT) -> str:
    try:
        r = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0:
            return r.stdout.strip()
    except OSError:
        pass
    return "unknown"


# ------------------------------------------------------------------------------
# Main harness runner
# ------------------------------------------------------------------------------


def run_microbench(
    *,
    build_dir: Path = ROOT / "build" / "cpu-check-native",
    bench_cmd: list[str] | None = None,
    quant_bench_cmd: list[str] | None = None,
    pairs: list[str] | None = None,
    threads: list[int] | None = None,
    nts: list[int] | None = None,
    mb: int = 512,
    rounds: int = 5,
    inner_reps: int = 1,
    part: str = "gu",
    arms: list[tuple[str, dict[str, str]]] | None = None,
    include_quant_bench: bool = False,
    include_pacer_sim: bool = False,
    dry_run: bool = False,
    sysfs_root: Path = Path("/sys"),
    meminfo_path: Path = Path("/proc/meminfo"),
    max_temp_delta_c: float = 10.0,
    cooldown_c: float | None = None,
    cooldown_timeout_s: float = 60.0,
    cooldown_poll_s: float = 1.0,
    json_out: Path | None = None,
    md_out: Path | None = None,
) -> dict[str, Any]:
    pair_list = pairs if pairs is not None else DEFAULT_PAIRS.split(",")
    thread_list = threads if threads is not None else [1, 8]
    nt_list = nts if nts is not None else [1, 2, 4, 8]
    arm_list = list(arms) if arms is not None else list(DEFAULT_ARMS)

    if bench_cmd is not None:
        resolved_kq_cmd: list[str] | None = list(bench_cmd)
    else:
        kq_bin = resolve_binary(build_dir, "kq_cpu_bench")
        resolved_kq_cmd = [str(kq_bin)] if kq_bin is not None else None

    if quant_bench_cmd is not None:
        resolved_qb_cmd: list[str] | None = list(quant_bench_cmd)
    else:
        qb_bin = resolve_binary(build_dir, "quant_bench")
        resolved_qb_cmd = [str(qb_bin)] if qb_bin is not None else None

    telemetry_before = sample_host_telemetry(sysfs_root=sysfs_root, meminfo_path=meminfo_path)

    kq_args = [
        "--pairs",
        ",".join(pair_list),
        "--threads",
        ",".join(str(t) for t in thread_list),
        "--nt",
        ",".join(str(n) for n in nt_list),
        "--mb",
        str(mb),
        "--reps",
        str(inner_reps),
        "--part",
        part,
    ]

    report: dict[str, Any] = {
        "schema": "strata-photon/cpu-microbench/v1",
        "status": "ok",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": {
            "git_sha": _git_short_sha(),
            "platform": platform.system(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "privacy_note": "Hostname and username intentionally omitted; repo and home paths redacted.",
        },
        "config": {
            "pairs": pair_list,
            "pair_assumption": (
                "/iq4_nl is a representative down-projection default because the served model's "
                "down-projection format is not documented in the repository; --part defaults to 'gu'."
            ),
            "threads": thread_list,
            "nt": nt_list,
            "mb": mb,
            "rounds": rounds,
            "inner_reps": inner_reps,
            "round_sample_kind": "single_run" if inner_reps == 1 else "kq_cpu_bench_median_of_inner_reps",
            "part": part,
            "arms": [{"name": name, "env": dict(env_overrides)} for name, env_overrides in arm_list],
        },
        "telemetry_before": telemetry_before,
        "telemetry_after": telemetry_before,
        "cooldown_waits": [],
        "advisories": [],
        "failed": [],
        "commands_run": [],
        "results": {},
    }

    if dry_run:
        report["status"] = "dry_run"
        base_cmd = resolved_kq_cmd or [str(build_dir / "kq_cpu_bench")]
        for r in range(rounds):
            for arm_name, env_ov in rotated_arms(arm_list, r):
                report["commands_run"].append(
                    {
                        "round": r,
                        "arm": arm_name,
                        "env": dict(env_ov),
                        "cmd": redact_cmd(base_cmd + kq_args),
                    }
                )
        if include_pacer_sim:
            _attach_synthetic_pacer_sim(report)
        _write_outputs(report, json_out=json_out, md_out=md_out)
        return report

    if resolved_kq_cmd is None:
        report["status"] = "not_run"
        report["reason"] = f"kq_cpu_bench binary not found under {redact_text(str(build_dir))}"
        report["build_instructions"] = BUILD_INSTRUCTIONS
        if include_pacer_sim:
            _attach_synthetic_pacer_sim(report)
        _write_outputs(report, json_out=json_out, md_out=md_out)
        return report

    # Collect per-(pair, nt, threads) per-arm round samples.
    # key -> arm -> {"gbs": [...], "ms": [...]}
    cells: dict[tuple[str, int, int], dict[str, dict[str, list[float]]]] = {}

    for r in range(rounds):
        if r > 0 and cooldown_c is not None:
            t_wait0 = time.monotonic()
            timed_out = False
            while True:
                cur_t = sample_host_telemetry(sysfs_root=sysfs_root, meminfo_path=meminfo_path)["cpu_c"]
                if cur_t is None or cur_t <= cooldown_c:
                    break
                elapsed = time.monotonic() - t_wait0
                if elapsed >= cooldown_timeout_s:
                    timed_out = True
                    break
                time.sleep(min(cooldown_poll_s, max(0.005, cooldown_timeout_s - elapsed)))
            report["cooldown_waits"].append(
                {
                    "before_round": r,
                    "target_cpu_c": cooldown_c,
                    "waited_s": round(time.monotonic() - t_wait0, 3),
                    "timed_out": timed_out,
                }
            )

        for arm_name, env_ov in rotated_arms(arm_list, r):
            env = dict(os.environ)
            # Clear arm control variables so prior env does not contaminate another arm.
            for k in ("STRATA_NO_ZEN5_ASM", "STRATA_NO_IQ512_VBMI", "STRATA_FORCE_ISA", "STRATA_FORCE_AVX2"):
                env.pop(k, None)
            env.update(env_ov)
            cmd = resolved_kq_cmd + kq_args
            report["commands_run"].append(
                {
                    "round": r,
                    "arm": arm_name,
                    "env": dict(env_ov),
                    "cmd": redact_cmd(cmd),
                }
            )
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                report["failed"].append(
                    {
                        "round": r,
                        "arm": arm_name,
                        "returncode": proc.returncode,
                        "stderr_tail": redact_text(proc.stderr.strip()[-400:]),
                    }
                )
                continue
            parsed = parse_kq_cpu_bench_output(proc.stdout)
            for row in parsed:
                key = (row["pair"], row["nt"], row["threads"])
                arm_map = cells.setdefault(key, {})
                bucket = arm_map.setdefault(arm_name, {"gbs": [], "ms": []})
                bucket["gbs"].append(row["gbs"])
                bucket["ms"].append(row["ms_per_expert"])

    # Aggregate statistics & compute speedups vs avx2_forced and avx512_vbmi_cpp.
    for key in sorted(cells.keys()):
        pair, nt, th = key
        cell_id = f"{pair}|nt={nt}|threads={th}"
        arm_summaries: dict[str, Any] = {}
        for arm_name, _ in arm_list:
            b = cells[key].get(arm_name)
            if not b or not b["gbs"]:
                continue
            st = summarize_samples(b["gbs"])
            arm_summaries[arm_name] = {
                "rounds_gbs": [round(x, 4) for x in b["gbs"]],
                "rounds_ms_per_expert": [round(x, 4) for x in b["ms"]],
                **st,
                "speedup_vs_avx2": None,
                "speedup_vs_no_asm": None,
            }
        avx2_med = arm_summaries.get("avx2_forced", {}).get("median")
        no_asm_med = arm_summaries.get("avx512_vbmi_cpp", {}).get("median")
        for arm_name, entry in arm_summaries.items():
            med = entry.get("median")
            if med is not None and avx2_med and avx2_med > 0.0:
                entry["speedup_vs_avx2"] = round(med / avx2_med, 4)
            if med is not None and no_asm_med and no_asm_med > 0.0:
                entry["speedup_vs_no_asm"] = round(med / no_asm_med, 4)
        report["results"][cell_id] = {
            "pair": pair,
            "nt": nt,
            "threads": th,
            "arms": arm_summaries,
        }

    # Optional quant_bench execution.
    if include_quant_bench:
        qb_rows: list[dict[str, Any]] = []
        if resolved_qb_cmd is None:
            report["quant_bench"] = {
                "status": "not_run",
                "reason": f"quant_bench binary not found under {redact_text(str(build_dir))}",
                "rows": [],
            }
        else:
            for arith in QUANT_BENCH_ARITHS:
                for qtype in QUANT_BENCH_TYPES:
                    qcmd = resolved_qb_cmd + ["--arith", arith, "--type", qtype, "--mb", str(mb), "--reps", str(max(1, inner_reps))]
                    proc = subprocess.run(qcmd, capture_output=True, text=True)
                    if proc.returncode != 0:
                        report["failed"].append(
                            {
                                "round": -1,
                                "arm": f"quant_bench:{arith}:{qtype}",
                                "returncode": proc.returncode,
                                "stderr_tail": redact_text(proc.stderr.strip()[-400:]),
                            }
                        )
                        continue
                    qb_rows.extend(parse_quant_bench_output(proc.stdout, arith=arith))
            report["quant_bench"] = {"status": "ok", "rows": qb_rows}

    telemetry_after = sample_host_telemetry(sysfs_root=sysfs_root, meminfo_path=meminfo_path)
    report["telemetry_after"] = telemetry_after

    # Advisories: powersave governor or large CPU temperature drift.
    all_govs = set(telemetry_before.get("governors") or ()) | set(telemetry_after.get("governors") or ())
    if "powersave" in all_govs:
        report["advisories"].append(
            "CPU frequency governor includes 'powersave'; switch to 'performance' for lower run-to-run variance."
        )
    t_b = telemetry_before.get("cpu_c")
    t_a = telemetry_after.get("cpu_c")
    if t_b is not None and t_a is not None and abs(t_a - t_b) > max_temp_delta_c:
        report["advisories"].append(
            f"CPU temperature drifted by {t_a - t_b:+.2f} C (exceeds --max-temp-delta-c {max_temp_delta_c:.1f} C)."
        )

    if report["failed"] and not report["results"]:
        report["status"] = "failed"
    elif report["failed"]:
        report["status"] = "partial_failure"

    if include_pacer_sim:
        _attach_synthetic_pacer_sim(report)

    _write_outputs(report, json_out=json_out, md_out=md_out)
    return report


def _attach_synthetic_pacer_sim(report: dict[str, Any]) -> None:
    tools_dir = str(ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import nvme_pacer_sim  # noqa: PLC0415

    report["synthetic_pacer_sim"] = {
        "synthetic_not_measured": True,
        "note": "Synthetic simulation from tools/nvme_pacer_sim.py — not a hardware measurement",
        "ambient_hot": nvme_pacer_sim.simulate_cold_load(profile="ambient-hot"),
    }


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Strata Photon CPU Micro-Bench Report",
        "",
        f"- **Status:** `{report['status']}`",
        f"- **UTC Timestamp:** `{report['timestamp_utc']}`",
        f"- **Commit:** `{report['provenance']['git_sha']}` ({report['provenance']['platform']} {report['provenance']['machine']}, {report['provenance']['cpu_count']} CPUs)",
        f"- **Config:** pairs=`{','.join(report['config']['pairs'])}`, part=`{report['config']['part']}`, mb=`{report['config']['mb']}`, rounds=`{report['config']['rounds']}`, inner_reps=`{report['config']['inner_reps']}` (`{report['config']['round_sample_kind']}`)",
        "",
    ]
    if report["status"] == "not_run":
        lines.append(f"Not run: {report.get('reason', 'binary missing')}. Build with: `{report.get('build_instructions', BUILD_INSTRUCTIONS)}`")
        return "\n".join(lines) + "\n"

    if report["results"]:
        lines.append("| Pair | nt | Threads | Arm | Median GB/s | Min–Max GB/s | CV % | vs AVX2 | vs No-ASM |")
        lines.append("| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
        for cell in report["results"].values():
            for arm_name, st in cell["arms"].items():
                vs_a2 = f"{st['speedup_vs_avx2']:.3f}x" if st["speedup_vs_avx2"] is not None else "n/a"
                vs_na = f"{st['speedup_vs_no_asm']:.3f}x" if st["speedup_vs_no_asm"] is not None else "n/a"
                lines.append(
                    f"| `{cell['pair']}` | {cell['nt']} | {cell['threads']} | `{arm_name}` | "
                    f"{st['median']:.2f} | {st['min']:.2f}–{st['max']:.2f} | {st['cv_pct']:.2f}% | {vs_a2} | {vs_na} |"
                )
        lines.append("")

    if report["advisories"]:
        lines.append("## Advisories")
        for adv in report["advisories"]:
            lines.append(f"- {adv}")
        lines.append("")

    if report["failed"]:
        lines.append("## Failed Invocations")
        for f in report["failed"]:
            lines.append(f"- round={f['round']} arm=`{f['arm']}` rc={f['returncode']}")
        lines.append("")

    if "synthetic_pacer_sim" in report:
        lines.append("## Synthetic Pacer Simulation (Not a Hardware Measurement)")
        sim = report["synthetic_pacer_sim"]["ambient_hot"]
        lines.append(
            f"- {report['synthetic_pacer_sim']['note']}: `ambient-hot` duration={sim['timing']['total_duration_s']} s, "
            f"effective={sim['timing']['effective_gibs']} GiB/s"
        )
        lines.append("")

    return "\n".join(lines)


def format_text(report: dict[str, Any]) -> str:
    lines = [
        f"photon_cpu_microbench: status={report['status']} git={report['provenance']['git_sha']} "
        f"part={report['config']['part']} mb={report['config']['mb']} rounds={report['config']['rounds']} "
        f"inner_reps={report['config']['inner_reps']} ({report['config']['round_sample_kind']})",
    ]
    tb = report["telemetry_before"]
    ta = report["telemetry_after"]
    lines.append(
        f"  telemetry before: gov={tb['governors'] or 'unavailable'} freq_mhz={tb['cur_freq_mhz_median']} "
        f"cpu_c={tb['cpu_c']} nvme_c={tb['nvme_c']} mem_mib={tb['mem_avail_mib']}"
    )
    if report["status"] == "not_run":
        lines.append(f"  not_run: {report.get('reason', '')}")
        lines.append(f"  build:   {report.get('build_instructions', BUILD_INSTRUCTIONS)}")
        return "\n".join(lines)
    if report["status"] == "dry_run":
        lines.append(f"  dry_run: planned {len(report['commands_run'])} interleaved arm invocations")
        return "\n".join(lines)

    for cell in report["results"].values():
        lines.append(f"  {cell['pair']} nt={cell['nt']} threads={cell['threads']}:")
        for arm_name, st in cell["arms"].items():
            vs_a2 = f"{st['speedup_vs_avx2']:.3f}x" if st["speedup_vs_avx2"] is not None else "n/a"
            vs_na = f"{st['speedup_vs_no_asm']:.3f}x" if st["speedup_vs_no_asm"] is not None else "n/a"
            lines.append(
                f"    {arm_name:<16s} med={st['median']:6.2f} GB/s [{st['min']:.2f}..{st['max']:.2f}] "
                f"cv={st['cv_pct']:5.2f}% vs_avx2={vs_a2} vs_no_asm={vs_na}"
            )
    lines.append(
        f"  telemetry after:  gov={ta['governors'] or 'unavailable'} freq_mhz={ta['cur_freq_mhz_median']} "
        f"cpu_c={ta['cpu_c']} nvme_c={ta['nvme_c']} mem_mib={ta['mem_avail_mib']}"
    )
    for adv in report["advisories"]:
        lines.append(f"  ADVISORY: {adv}")
    if report["failed"]:
        lines.append(f"  FAILED invocations: {len(report['failed'])}")
    if "synthetic_pacer_sim" in report:
        lines.append(f"  SYNTHETIC (not measured): {report['synthetic_pacer_sim']['note']}")
    return "\n".join(lines)


def _write_outputs(report: dict[str, Any], *, json_out: Path | None, md_out: Path | None) -> None:
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(format_markdown(report), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Cross-platform interleaved A/B CPU throughput & thermal-governor micro-bench harness. "
            "Defaults to --part gu over iq3_s/iq4_nl,iq2_s/iq4_nl,iq3_xxs/iq4_nl (/iq4_nl is a "
            "representative down-projection default)."
        )
    )
    ap.add_argument("--build-dir", type=Path, default=ROOT / "build" / "cpu-check-native", help="Directory containing kq_cpu_bench[.exe]")
    ap.add_argument("--bench-cmd", type=str, default=None, help="Explicit command string overriding kq_cpu_bench resolution")
    ap.add_argument("--quant-bench-cmd", type=str, default=None, help="Explicit command string overriding quant_bench resolution")
    ap.add_argument("--quick", action="store_true", help="Short preset: --mb 64 --rounds 3 --threads 1,4 --nt 1,4 --part gu")
    ap.add_argument("--pairs", type=str, default=DEFAULT_PAIRS, help=f"Comma-separated gate_up/down pairs (default: {DEFAULT_PAIRS})")
    ap.add_argument("--threads", type=str, default=None, help="Comma-separated thread counts (default: 1,8; --quick: 1,4)")
    ap.add_argument("--nt", type=str, default=None, help="Comma-separated token widths (default: 1,2,4,8; --quick: 1,4)")
    ap.add_argument("--mb", type=int, default=None, help="Weight working set MB (default: 512; --quick: 64)")
    ap.add_argument("--rounds", type=int, default=None, help="Interleaved outer rounds (default: 5; --quick: 3)")
    ap.add_argument("--inner-reps", type=int, default=1, help="Passed as --reps to kq_cpu_bench (default: 1)")
    ap.add_argument("--part", choices=("gu", "down", "both"), default="gu", help="Projection part to time (default: gu)")
    ap.add_argument("--include-quant-bench", action="store_true", help="Also invoke quant_bench for avx2 & generic contracts")
    ap.add_argument("--include-pacer-sim", action="store_true", help="Opt-in: append strictly labeled synthetic pacer simulation")
    ap.add_argument("--sysfs-root", type=Path, default=Path("/sys"), help="Linux sysfs root (default: /sys)")
    ap.add_argument("--meminfo-path", type=Path, default=Path("/proc/meminfo"), help="Linux meminfo path (default: /proc/meminfo)")
    ap.add_argument("--max-temp-delta-c", type=float, default=10.0, help="Advisory threshold for CPU temp drift in C (default: 10.0)")
    ap.add_argument("--cooldown-c", type=float, default=None, help="Optional CPU temp ceiling (C) to cool down to between rounds")
    ap.add_argument("--cooldown-timeout-s", type=float, default=60.0, help="Cooldown gate timeout in seconds (default: 60.0)")
    ap.add_argument("--cooldown-poll-s", type=float, default=1.0, help="Cooldown polling interval in seconds (default: 1.0)")
    ap.add_argument("--dry-run", action="store_true", help="Print planned interleaved schedule without running binaries")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report")
    ap.add_argument("--md-out", type=Path, default=None, help="Optional path to write Markdown report")
    ap.add_argument("--format", choices=("text", "json"), default="text", help="Stdout format (default: text)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    mb = args.mb if args.mb is not None else (64 if args.quick else 512)
    rounds = args.rounds if args.rounds is not None else (3 if args.quick else 5)
    threads_raw = args.threads if args.threads is not None else ("1,4" if args.quick else "1,8")
    nt_raw = args.nt if args.nt is not None else ("1,4" if args.quick else "1,2,4,8")

    pairs = [p.strip() for p in args.pairs.split(",") if p.strip()]
    threads = [int(x.strip()) for x in threads_raw.split(",") if x.strip()]
    nts = [int(x.strip()) for x in nt_raw.split(",") if x.strip()]

    bench_cmd = shlex.split(args.bench_cmd, posix=(os.name != "nt")) if args.bench_cmd else None
    qb_cmd = shlex.split(args.quant_bench_cmd, posix=(os.name != "nt")) if args.quant_bench_cmd else None

    report = run_microbench(
        build_dir=args.build_dir,
        bench_cmd=bench_cmd,
        quant_bench_cmd=qb_cmd,
        pairs=pairs,
        threads=threads,
        nts=nts,
        mb=mb,
        rounds=rounds,
        inner_reps=max(1, args.inner_reps),
        part=args.part,
        include_quant_bench=args.include_quant_bench,
        include_pacer_sim=args.include_pacer_sim,
        dry_run=args.dry_run,
        sysfs_root=args.sysfs_root,
        meminfo_path=args.meminfo_path,
        max_temp_delta_c=args.max_temp_delta_c,
        cooldown_c=args.cooldown_c,
        cooldown_timeout_s=args.cooldown_timeout_s,
        cooldown_poll_s=args.cooldown_poll_s,
        json_out=args.json_out,
        md_out=args.md_out,
    )

    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(format_text(report))
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
