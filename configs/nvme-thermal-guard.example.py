#!/usr/bin/env python3
"""Reference software thermal and memory guard for long-running Strata Photon sessions.

Polls Linux `/sys/class/hwmon` NVMe/CPU sensors and `/proc/meminfo` `MemAvailable`, writing
numeric JSONL telemetry samples and optionally signaling a child engine PID if hardware
safety thresholds are exceeded:
  - NVMe >= 80.0 C : soft-pace warning state (clears at <= 78.5 C)
  - NVMe >= 84.0 C : SIGTERM clean stop
  - CPU  >= 88.0 C : SIGTERM clean stop
  - MemAvailable < 2048 MiB : SIGTERM clean stop before Linux swap thrash
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path


def read_hwmon_max_c(hwmon_root: Path, sensor_names: set[str]) -> float:
    best = -1.0
    if not hwmon_root.is_dir():
        return best
    for entry in hwmon_root.iterdir():
        name_file = entry / "name"
        try:
            name = name_file.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if name not in sensor_names:
            continue
        for attr in entry.iterdir():
            fn = attr.name
            if fn.startswith("temp") and fn.endswith("_input"):
                try:
                    milli = int(attr.read_text(encoding="utf-8").strip())
                except (OSError, ValueError):
                    continue
                best = max(best, milli / 1000.0)
    return best


def read_mem_available_mib(meminfo_path: Path = Path("/proc/meminfo")) -> float:
    try:
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return -1.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Reference NVMe thermal and memory guard")
    ap.add_argument("--pid", type=int, default=0, help="Optional engine PID to signal on hard threshold")
    ap.add_argument("--interval-sec", type=float, default=3.0, help="Polling interval in seconds")
    ap.add_argument("--nvme-pace-c", type=float, default=80.0, help="Soft-pace threshold (C)")
    ap.add_argument("--nvme-stop-c", type=float, default=84.0, help="Hard-stop NVMe threshold (C)")
    ap.add_argument("--cpu-stop-c", type=float, default=88.0, help="Hard-stop CPU threshold (C)")
    ap.add_argument("--min-mem-mib", type=float, default=2048.0, help="Minimum MemAvailable (MiB)")
    ap.add_argument("--hwmon-root", type=Path, default=Path("/sys/class/hwmon"))
    ap.add_argument("--log-jsonl", type=Path, default=None, help="Optional numeric telemetry JSONL path")
    ap.add_argument("--once", action="store_true", help="Sample once, print JSON, and exit")
    args = ap.parse_args()

    pacing_active = False
    while True:
        nvme_c = read_hwmon_max_c(args.hwmon_root, {"nvme"})
        cpu_c = read_hwmon_max_c(args.hwmon_root, {"k10temp", "coretemp", "zenpower"})
        mem_mib = read_mem_available_mib()

        if not pacing_active and nvme_c >= args.nvme_pace_c:
            pacing_active = True
        elif pacing_active and 0.0 <= nvme_c <= (args.nvme_pace_c - 1.5):
            pacing_active = False

        stop_reason = None
        if nvme_c >= args.nvme_stop_c:
            stop_reason = f"nvme_c {nvme_c:.2f} >= {args.nvme_stop_c:.2f}"
        elif cpu_c >= args.cpu_stop_c:
            stop_reason = f"cpu_c {cpu_c:.2f} >= {args.cpu_stop_c:.2f}"
        elif 0.0 <= mem_mib < args.min_mem_mib:
            stop_reason = f"MemAvailable {mem_mib:.1f} MiB < {args.min_mem_mib:.1f} MiB"

        sample = {
            "time": round(time.time(), 2),
            "nvme_c": round(nvme_c, 2) if nvme_c >= 0.0 else None,
            "cpu_c": round(cpu_c, 2) if cpu_c >= 0.0 else None,
            "mem_avail_mib": round(mem_mib, 1) if mem_mib >= 0.0 else None,
            "pacing": pacing_active,
            "stop_reason": stop_reason,
        }
        line = json.dumps(sample, separators=(",", ":"))
        if args.log_jsonl is not None:
            args.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with args.log_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

        if args.once:
            print(line)
            return 2 if stop_reason else 0

        if stop_reason is not None:
            print(f"thermal-guard: stopping ({stop_reason})", file=sys.stderr)
            if args.pid > 0:
                try:
                    os.kill(args.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            return 2

        time.sleep(max(0.1, args.interval_sec))


if __name__ == "__main__":
    raise SystemExit(main())
