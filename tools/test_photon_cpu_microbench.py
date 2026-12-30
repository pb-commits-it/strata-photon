"""Offline cross-platform tests for tools/photon_cpu_microbench.py.

    pytest tools/test_photon_cpu_microbench.py
"""
from __future__ import annotations

import getpass
import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import photon_cpu_microbench as mb  # noqa: E402


class MicrobenchParserAndSysfsTests(unittest.TestCase):
    def test_kq_and_quant_bench_parsers_and_stats(self) -> None:
        # Includes single-digit %2d leading-space thread count ("threads  1:") and 2-digit ("threads 16:").
        kq_out = """
kq_cpu_bench: AMD Ryzen 7 9700X (avx2 1, avx512 1), 64 MB of blobs per format

iq3_s/iq4_nl: 64 experts of 1.372 MB (88 MB)
  nt 1 threads  1:   18.4 GB/s of weights (0.049 ms per expert per thread)
  nt 1 threads 16:   55.2 GB/s of weights (0.261 ms per expert per thread)
  nt 4 threads  4:   49.0 GB/s of weights (0.074 ms per expert per thread)

iq2_s/iq4_nl: 64 experts of 1.150 MB (74 MB)
  nt 1 threads  1:   21.0 GB/s of weights (0.036 ms per expert per thread)
"""
        parsed = mb.parse_kq_cpu_bench_output(kq_out)
        self.assertEqual(len(parsed), 4)
        self.assertEqual(parsed[0]["pair"], "iq3_s/iq4_nl")
        self.assertEqual(parsed[0]["nt"], 1)
        self.assertEqual(parsed[0]["threads"], 1)
        self.assertAlmostEqual(parsed[0]["gbs"], 18.4)
        self.assertAlmostEqual(parsed[0]["ms_per_expert"], 0.049)
        self.assertEqual(parsed[1]["threads"], 16)
        self.assertEqual(parsed[3]["pair"], "iq2_s/iq4_nl")

        qb_out = """
quant_bench: contract avx2, best isa avx512, DRAM set 64 MB, L2 set 256 KB, n=4096, median of 3
  iq3_s    dot_iq3_s_q8_K_avx2        avx2    DRAM  24.50 GB/s   L2  42.10 GB/s
  iq4_nl   dot_iq4_nl_q8_0_avx2       avx2    DRAM  31.20 GB/s   L2  51.80 GB/s
"""
        qparsed = mb.parse_quant_bench_output(qb_out, arith="avx2")
        self.assertEqual(len(qparsed), 2)
        self.assertEqual(qparsed[0]["type"], "iq3_s")
        self.assertAlmostEqual(qparsed[0]["dram_gbs"], 24.50)
        self.assertAlmostEqual(qparsed[0]["l2_gbs"], 42.10)

        st = mb.summarize_samples([10.0, 12.0, 14.0])
        self.assertAlmostEqual(st["median"], 12.0)
        self.assertAlmostEqual(st["min"], 10.0)
        self.assertAlmostEqual(st["max"], 14.0)
        self.assertGreater(st["cv_pct"], 0.0)

    def test_synthetic_sysfs_governor_freq_hwmon_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sp_sysfs_") as td:
            root = Path(td)
            cpu0 = root / "devices" / "system" / "cpu" / "cpu0" / "cpufreq"
            cpu0.mkdir(parents=True)
            (cpu0 / "scaling_governor").write_text("powersave\n", encoding="utf-8")
            (cpu0 / "scaling_cur_freq").write_text("4250000\n", encoding="utf-8")

            hw0 = root / "class" / "hwmon" / "hwmon0"
            hw0.mkdir(parents=True)
            (hw0 / "name").write_text("k10temp\n", encoding="utf-8")
            (hw0 / "temp1_input").write_text("57250\n", encoding="utf-8")

            hw1 = root / "class" / "hwmon" / "hwmon1"
            hw1.mkdir(parents=True)
            (hw1 / "name").write_text("nvme\n", encoding="utf-8")
            # Composite temp1_input (51.5 C) MUST take precedence over hotter temp2_input (74.0 C).
            (hw1 / "temp1_input").write_text("51500\n", encoding="utf-8")
            (hw1 / "temp2_input").write_text("74000\n", encoding="utf-8")

            meminfo = root / "meminfo"
            meminfo.write_text("MemTotal:       65536000 kB\nMemAvailable:   32768000 kB\n", encoding="utf-8")

            snap = mb.sample_host_telemetry(sysfs_root=root, meminfo_path=meminfo)
            self.assertEqual(snap["governors"], ["powersave"])
            self.assertAlmostEqual(snap["cur_freq_mhz_median"], 4250.0)
            self.assertAlmostEqual(snap["cpu_c"], 57.25)
            self.assertAlmostEqual(snap["nvme_c"], 51.5)
            self.assertAlmostEqual(snap["mem_avail_mib"], 32000.0)

            # Missing sysfs degrades gracefully without raising.
            missing = mb.sample_host_telemetry(sysfs_root=root / "absent", meminfo_path=root / "absent_mem")
            self.assertEqual(missing["governors"], [])
            self.assertIsNone(missing["cpu_c"])
            self.assertIsNone(missing["nvme_c"])
            self.assertIsNone(missing["mem_avail_mib"])


class MicrobenchCrossPlatformStubTests(unittest.TestCase):
    def test_cyclic_rotation_cooldown_failure_recording_privacy_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sp_mb_stub_") as td:
            tmp = Path(td)
            order_log = tmp / "order.jsonl"
            stub = tmp / "kq_stub.py"
            stub.write_text(
                "import json, os, sys\n"
                f"log_path = {str(order_log)!r}\n"
                "env = os.environ\n"
                "if env.get('STRATA_FORCE_ISA') == 'avx2':\n"
                "    arm, gbs = 'avx2_forced', 20.0\n"
                "elif env.get('STRATA_NO_IQ512_VBMI') == '1':\n"
                "    arm, gbs = 'avx512_no_vbmi', 25.0\n"
                "elif env.get('STRATA_NO_ZEN5_ASM') == '1':\n"
                "    arm, gbs = 'avx512_vbmi_cpp', 30.0\n"
                "else:\n"
                "    arm, gbs = 'zen5_asm', 40.0\n"
                "with open(log_path, 'a', encoding='utf-8') as f:\n"
                "    f.write(json.dumps({'arm': arm, 'argv': sys.argv[1:]}) + '\\n')\n"
                "if env.get('SP_FAIL_ARM') == arm:\n"
                "    sys.stderr.write('simulated stub error\\n')\n"
                "    sys.exit(3)\n"
                "print('iq3_s/iq4_nl: 64 experts of 1.372 MB (88 MB)')\n"
                "print(f'  nt 1 threads  1: {gbs:6.1f} GB/s of weights (0.050 ms per expert per thread)')\n"
                "print(f'  nt 4 threads  4: {gbs*2:6.1f} GB/s of weights (0.025 ms per expert per thread)')\n",
                encoding="utf-8",
            )

            # Synthetic sysfs with powersave + hot CPU temp (72 C) to test cooldown timeout and powersave warning.
            sysfs = tmp / "sys"
            cpu0 = sysfs / "devices" / "system" / "cpu" / "cpu0" / "cpufreq"
            cpu0.mkdir(parents=True)
            (cpu0 / "scaling_governor").write_text("powersave\n", encoding="utf-8")
            hw0 = sysfs / "class" / "hwmon" / "hwmon0"
            hw0.mkdir(parents=True)
            (hw0 / "name").write_text("k10temp\n", encoding="utf-8")
            (hw0 / "temp1_input").write_text("72000\n", encoding="utf-8")
            meminfo = tmp / "meminfo"
            meminfo.write_text("MemAvailable: 16384000 kB\n", encoding="utf-8")

            json_out = tmp / "report.json"
            md_out = tmp / "report.md"

            res = mb.run_microbench(
                bench_cmd=[sys.executable, str(stub)],
                pairs=["iq3_s/iq4_nl"],
                threads=[1, 4],
                nts=[1, 4],
                mb=64,
                rounds=3,
                inner_reps=1,
                part="gu",
                sysfs_root=sysfs,
                meminfo_path=meminfo,
                cooldown_c=60.0,
                cooldown_timeout_s=0.05,
                cooldown_poll_s=0.01,
                json_out=json_out,
                md_out=md_out,
                include_pacer_sim=False,
            )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["config"]["inner_reps"], 1)
            self.assertEqual(res["config"]["round_sample_kind"], "single_run")
            self.assertNotIn("synthetic_pacer_sim", res)

            # Exact cyclic rotation across 3 rounds of 4 arms:
            # round 0: [A,B,C,D], round 1: [B,C,D,A], round 2: [C,D,A,B].
            calls = [json.loads(line)["arm"] for line in order_log.read_text(encoding="utf-8").splitlines()]
            A, B, C, D = "zen5_asm", "avx512_vbmi_cpp", "avx512_no_vbmi", "avx2_forced"
            self.assertEqual(calls, [A, B, C, D, B, C, D, A, C, D, A, B])

            # Cooldown gate logged waits between rounds; powersave advisory emitted.
            self.assertEqual(len(res["cooldown_waits"]), 2)
            self.assertTrue(any("powersave" in a.lower() for a in res["advisories"]))

            # Verify speedups: zen5_asm (40) vs avx2_forced (20) == 2.0x; vs avx512_vbmi_cpp (30) == 1.333x.
            cell = res["results"]["iq3_s/iq4_nl|nt=1|threads=1"]
            self.assertAlmostEqual(cell["arms"]["zen5_asm"]["median"], 40.0)
            self.assertAlmostEqual(cell["arms"]["zen5_asm"]["speedup_vs_avx2"], 2.0, places=3)
            self.assertAlmostEqual(cell["arms"]["zen5_asm"]["speedup_vs_no_asm"], 40.0 / 30.0, places=3)

            # Privacy redaction: emitted JSON & Markdown must NOT leak hostname, username, or raw home path.
            emitted_json = json_out.read_text(encoding="utf-8")
            emitted_md = md_out.read_text(encoding="utf-8")
            home_str = str(Path.home())
            hostname = platform.node()
            username = getpass.getuser()
            for blob in (emitted_json, emitted_md):
                self.assertNotIn(home_str, blob)
                if hostname and len(hostname) > 2:
                    self.assertNotIn(hostname, blob)
                if username and len(username) > 2 and username.lower() not in ("user", "root"):
                    self.assertNotIn(f"/{username}/", blob)

            # Non-zero subprocess exit is recorded in failed (never dropped silently).
            old_fail = os.environ.get("SP_FAIL_ARM")
            os.environ["SP_FAIL_ARM"] = "avx2_forced"
            try:
                res_fail = mb.run_microbench(
                    bench_cmd=[sys.executable, str(stub)],
                    pairs=["iq3_s/iq4_nl"],
                    threads=[1],
                    nts=[1],
                    mb=64,
                    rounds=1,
                    inner_reps=2,
                    part="gu",
                    sysfs_root=sysfs,
                    meminfo_path=meminfo,
                )
            finally:
                if old_fail is None:
                    os.environ.pop("SP_FAIL_ARM", None)
                else:
                    os.environ["SP_FAIL_ARM"] = old_fail

            self.assertEqual(res_fail["config"]["inner_reps"], 2)
            self.assertEqual(res_fail["config"]["round_sample_kind"], "kq_cpu_bench_median_of_inner_reps")
            self.assertEqual(len(res_fail["failed"]), 1)
            self.assertEqual(res_fail["failed"][0]["arm"], "avx2_forced")
            self.assertEqual(res_fail["failed"][0]["returncode"], 3)

        # CLI --dry-run --quick --format json
        dry = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "photon_cpu_microbench.py"),
                "--dry-run",
                "--quick",
                "--format",
                "json",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        dry_data = json.loads(dry.stdout)
        self.assertEqual(dry_data["status"], "dry_run")
        self.assertEqual(dry_data["config"]["mb"], 64)
        self.assertEqual(dry_data["config"]["rounds"], 3)
        self.assertNotIn("synthetic_pacer_sim", dry_data)

    def test_missing_binary_honesty_and_opt_in_pacer_sim(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sp_mb_empty_") as td:
            # Missing binary -> status == "not_run", zero fabricated metrics.
            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "photon_cpu_microbench.py"),
                    "--build-dir",
                    td,
                    "--quick",
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            out = json.loads(res.stdout)
            self.assertEqual(out["status"], "not_run")
            self.assertEqual(out["results"], {})
            self.assertIn("cmake --preset cpu-check-native", out["build_instructions"])
            self.assertNotIn("synthetic_pacer_sim", out)

            # Opt-in --include-pacer-sim appends strictly segregated synthetic block.
            res_sim = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "photon_cpu_microbench.py"),
                    "--build-dir",
                    td,
                    "--quick",
                    "--include-pacer-sim",
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_sim.returncode, 0, res_sim.stderr)
            out_sim = json.loads(res_sim.stdout)
            self.assertIn("synthetic_pacer_sim", out_sim)
            self.assertIs(out_sim["synthetic_pacer_sim"]["synthetic_not_measured"], True)
            self.assertIn("not a hardware measurement", out_sim["synthetic_pacer_sim"]["note"].lower())

    def test_readme_subsection_5_present(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("tools/photon_cpu_microbench.py", readme)
        self.assertIn("kq_cpu_bench", readme)
        self.assertIn("--include-pacer-sim", readme)


if __name__ == "__main__":
    unittest.main()
