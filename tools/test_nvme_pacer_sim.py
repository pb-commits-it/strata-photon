"""Offline tests for tools/nvme_pacer_sim.py and shared golden FSM vectors.

    pytest tools/test_nvme_pacer_sim.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import nvme_pacer_sim as sim  # noqa: E402


VECTORS_PATH = ROOT / "tests" / "data" / "nvme_pacer_fsm_vectors.txt"
HEADER_PATH = ROOT / "include" / "strata" / "core" / "nvme_pacer.hpp"


class NvmePacerSimGoldenAndParityTests(unittest.TestCase):
    def test_constants_match_cpp_header(self) -> None:
        hdr = HEADER_PATH.read_text(encoding="utf-8")
        m_max = re.search(r"kDefaultArenaMaxNvmeC\s*=\s*([0-9.]+)", hdr)
        m_hys = re.search(r"kArenaNvmeHysteresisC\s*=\s*([0-9.]+)", hdr)
        m_pause = re.search(r"kDefaultArenaMaxPauseSec\s*=\s*([0-9.]+)", hdr)
        m_sleep = re.search(r"kDefaultPacedFallbackSleepMs\s*=\s*(\d+)", hdr)
        self.assertIsNotNone(m_max)
        self.assertIsNotNone(m_hys)
        self.assertIsNotNone(m_pause)
        self.assertIsNotNone(m_sleep)
        self.assertAlmostEqual(sim.DEFAULT_ARENA_MAX_NVME_C, float(m_max.group(1)))
        self.assertAlmostEqual(sim.ARENA_NVME_HYSTERESIS_C, float(m_hys.group(1)))
        self.assertAlmostEqual(sim.DEFAULT_ARENA_MAX_PAUSE_SEC, float(m_pause.group(1)))
        self.assertEqual(sim.DEFAULT_PACED_FALLBACK_SLEEP_MS, int(m_sleep.group(1)))

    def test_shared_golden_fsm_vectors(self) -> None:
        self.assertTrue(VECTORS_PATH.is_file(), f"missing {VECTORS_PATH}")
        cases_run = 0
        steps_run = 0
        fsm: sim.NvmePacerFsm | None = None
        configured_sleep_ms = 0
        case_name = ""

        for line_no, raw in enumerate(VECTORS_PATH.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            kind = parts[0]
            if kind == "CASE":
                case_name = parts[1]
                kv = dict(tok.split("=", 1) for tok in parts[2:])
                cfg = sim.NvmePacerConfig(
                    max_c=float(kv["max_c"]),
                    hysteresis_c=float(kv["hysteresis_c"]),
                    max_pause_ms=int(kv["max_pause_ms"]),
                    fallback_sleep_ms=int(kv["fallback_sleep_ms"]),
                )
                configured_sleep_ms = int(kv["configured_sleep_ms"])
                fsm = sim.NvmePacerFsm(cfg)
                cases_run += 1
            elif kind == "STEP":
                self.assertIsNotNone(fsm)
                now_ms = int(parts[1])
                cur_c = float(parts[2])
                exp_mode = sim.NvmePacerMode(parts[3])
                exp_sleep = int(parts[4])
                res = fsm.step(cur_c, now_ms)
                self.assertEqual(res.next_mode, exp_mode, f"{case_name} line {line_no}")
                self.assertEqual(fsm.mode, exp_mode, f"{case_name} line {line_no}")
                self.assertEqual(
                    fsm.effective_chunk_sleep_ms(configured_sleep_ms),
                    exp_sleep,
                    f"{case_name} line {line_no}",
                )
                steps_run += 1
            elif kind == "EXPIRE":
                self.assertIsNotNone(fsm)
                now_ms = int(parts[1])
                exp_expired = bool(int(parts[2]))
                exp_mode = sim.NvmePacerMode(parts[3])
                exp_sleep = int(parts[4])
                got_expired = fsm.expire_if_due(now_ms)
                self.assertEqual(got_expired, exp_expired, f"{case_name} line {line_no}")
                self.assertEqual(fsm.mode, exp_mode, f"{case_name} line {line_no}")
                self.assertEqual(
                    fsm.effective_chunk_sleep_ms(configured_sleep_ms),
                    exp_sleep,
                    f"{case_name} line {line_no}",
                )
                steps_run += 1
            else:
                self.fail(f"unknown directive {kind!r} on line {line_no}")

        self.assertGreaterEqual(cases_run, 7)
        self.assertGreaterEqual(steps_run, 25)

    def test_default_geometry_and_synthetic_profiles(self) -> None:
        # 48 layers * 3 roles * (512 / 16) = 4608 chunks; 46.84 * 1024 / 4608 ~= 10.4089 MiB.
        cool = sim.simulate_cold_load(profile="cool")
        self.assertEqual(cool["model_kind"], "synthetic_model_not_a_measurement")
        self.assertIn("not a hardware measurement", cool["disclaimer"].lower())
        self.assertEqual(cool["geometry"]["chunks_total"], 4608)
        self.assertAlmostEqual(cool["geometry"]["chunk_mib"], 46.84 * 1024.0 / 4608.0, places=3)
        self.assertEqual(cool["geometry"]["readers"], 6)
        self.assertEqual(cool["pacer_summary"]["pause_events"], 0)
        self.assertEqual(cool["pacer_summary"]["fallback_entries"], 0)
        self.assertAlmostEqual(cool["timing"]["effective_gibs"], 1.03, places=2)

        spike = sim.simulate_cold_load(profile="spike")
        self.assertGreaterEqual(spike["pacer_summary"]["pause_events"], 1)
        self.assertEqual(spike["pacer_summary"]["fallback_entries"], 0)
        self.assertGreater(spike["timing"]["total_duration_s"], cool["timing"]["total_duration_s"])

        hot = sim.simulate_cold_load(profile="ambient-hot")
        self.assertEqual(hot["pacer_summary"]["pause_events"], 1)
        self.assertGreaterEqual(hot["pacer_summary"]["fallback_entries"], 1)
        self.assertGreaterEqual(hot["pacer_summary"]["paused_time_s"], 15.0)
        self.assertGreater(hot["timing"]["effective_gibs"], 0.1)

        saw = sim.simulate_cold_load(profile="sawtooth")
        self.assertGreaterEqual(saw["pacer_summary"]["pause_events"], 1)

        rc = sim.simulate_cold_load(profile="rc")
        self.assertEqual(rc["model_kind"], "synthetic_model_not_a_measurement")
        self.assertIn("rc_parameters", rc)
        self.assertGreater(rc["timing"]["total_duration_s"], 0.0)

    def test_multi_reader_concurrency_does_not_overstate_paced_slowdown(self) -> None:
        # With large per-chunk sleep (100 ms) on an ambient-hot drive (max_pause_sec=0 -> immediate fallback),
        # 6 concurrent readers achieve much higher effective bandwidth than 1 reader (not 6x overstated slowdown).
        one_reader = sim.simulate_cold_load(
            profile="ambient-hot",
            arena_gib=2.0,
            chunk_mib=10.0,
            unthrottled_gibs=1.03,
            readers=1,
            max_pause_sec=0.0,
            fallback_sleep_ms=100,
        )
        six_readers = sim.simulate_cold_load(
            profile="ambient-hot",
            arena_gib=2.0,
            chunk_mib=10.0,
            unthrottled_gibs=1.03,
            readers=6,
            max_pause_sec=0.0,
            fallback_sleep_ms=100,
        )
        self.assertGreater(
            six_readers["timing"]["effective_gibs"],
            one_reader["timing"]["effective_gibs"] * 3.0,
        )
        self.assertLessEqual(six_readers["timing"]["effective_gibs"], 1.03 + 1e-6)

    def test_jsonl_telemetry_replay_and_profile_json(self) -> None:
        rows = [
            {"time": 1000.0, "nvme_c": 61.0, "cpu_c": 58.0, "mem_avail_mib": 12000.0},
            {"time": 1003.0, "nvme_c": 73.0, "cpu_c": 64.0, "mem_avail_mib": 9000.0},
            {"time": 1020.0, "nvme_c": 74.0, "cpu_c": 65.0, "mem_avail_mib": 8500.0},
            {"time": 1025.0, "nvme_c": 80.5, "cpu_c": 70.0, "mem_avail_mib": 4000.0},
            {"time": 1028.0, "nvme_c": 78.0, "cpu_c": 68.0, "mem_avail_mib": 3500.0},
            {"time": 1031.0, "nvme_c": None, "cpu_c": None, "mem_avail_mib": 1900.0},
            {"time": 1034.0, "nvme_c": 84.5, "cpu_c": 89.0, "mem_avail_mib": 5000.0},
        ]
        with tempfile.TemporaryDirectory(prefix="sp_pacer_sim_") as td:
            jpath = Path(td) / "runtime-telemetry-sample.jsonl"
            jpath.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\nnot-json\n\n",
                encoding="utf-8",
            )
            profile_path = ROOT / "configs" / "strata-q8g-128k-lossless.example.json"
            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "nvme_pacer_sim.py"),
                    "--telemetry-jsonl",
                    str(jpath),
                    "--profile-json",
                    str(profile_path),
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["model_kind"], "synthetic_model_not_a_measurement")
            self.assertEqual(data["telemetry_replay"]["valid_rows"], 7)
            self.assertEqual(data["telemetry_replay"]["skipped_lines"], 1)
            # Profile uses arena_load_cap_c=72.0, max_pause_sec=15.0:
            # 1003s (73.0 C) -> Paused (#1), 1020s (+17s) -> PacedFallback (#1),
            # 1031s (None -> -1.0 C sensor dropout) -> FullSpeed resume (#1),
            # 1034s (84.5 C) -> re-enters Paused (#2).
            self.assertEqual(data["telemetry_replay"]["pacer"]["max_c"], 72.0)
            self.assertEqual(data["telemetry_replay"]["pacer"]["pause_events"], 2)
            self.assertEqual(data["telemetry_replay"]["pacer"]["fallback_entries"], 1)
            self.assertEqual(data["telemetry_replay"]["pacer"]["resumes"], 1)
            # Runtime guard thresholds from profile: pace=80, nvme_stop=84, cpu_stop=88, min_mem=2048.
            # 1025s (80.5) -> soft pace #1, 1028s (78.0 <= 78.5) -> clear #1, 1034s (84.5) -> soft pace #2 + hard stop.
            rg = data["telemetry_replay"]["runtime_guard"]
            self.assertEqual(rg["soft_pace_entries"], 2)
            self.assertEqual(rg["soft_pace_clears"], 1)
            self.assertEqual(rg["low_mem_stops"], 1)
            self.assertEqual(rg["nvme_hard_stops"], 1)
            self.assertEqual(rg["cpu_hard_stops"], 1)

    def test_cli_text_banner_and_readme_subsection_1(self) -> None:
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "nvme_pacer_sim.py"), "--profile", "ambient-hot", "--format", "text"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Synthetic model — not a hardware measurement", res.stdout)

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("## v0.2 Offline Verification & Systems Tooling", readme)
        self.assertIn("tools/nvme_pacer_sim.py", readme)
        self.assertIn("nvme_pacer_fsm_test", readme)


if __name__ == "__main__":
    unittest.main()
