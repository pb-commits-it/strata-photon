"""Offline tests for configs/launch-profile.schema.json and tools/validate_photon_config.py.

    pytest tools/test_validate_photon_config.py
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import validate_photon_config as vpc  # noqa: E402

SCHEMA_PATH = ROOT / "configs" / "launch-profile.schema.json"
EXAMPLE_PROFILE = ROOT / "configs" / "strata-q8g-128k-lossless.example.json"


def _make_clean_synthetic_profile() -> dict:
    """Neutral synthetic high-headroom profile (96 GB RAM, 24 GB VRAM) passing --example-mode --strict."""
    return {
        "schema": "strata-photon/launch-profile/v1",
        "model": {
            "repository": "example/qwen3.8-flash-next-iq3s-synthetic",
            "quantization": "IQ3_S",
            "served_model_id": "example-qwen3.8-flash-next-iq3s-synthetic",
            "expert_arena_gib": 46.84,
            "gguf_path": "./models/example-qwen3.8-flash-next-iq3s-synthetic.gguf",
            "pack_dir": "./models/pack-synthetic",
        },
        "hardware_profile": {
            "gpu": "24 GB Example GPU (sm_120)",
            "cpu": "8C/16T x86-64 AVX-512 VBMI/VNNI",
            "ram_gib": 96,
            "storage": "2 TB NVMe SSD",
            "vram_gib": 24,
            "backend": "cuda",
        },
        "engine_cli_example": [
            "--native",
            "./models/example-qwen3.8-flash-next-iq3s-synthetic.gguf",
            "--pack",
            "./models/pack-synthetic",
            "--max-context",
            "131072",
            "--prefill",
            "auto",
            "--spec",
            "4",
            "--spec-min-p",
            "0.5",
            "--serve",
        ],
        "engine_cli_mtp_optional": [
            "--mtp",
            "./models/mtp/rt",
        ],
        "server": {
            "http_frontend": "python3 -m serve.server --engine strata --config <strata-config.json>",
            "bind_host": "127.0.0.1",
            "bind_port": 8091,
            "ctx_len": 131072,
            "draft_mode": "mtp",
            "arithmetic": "lossless_0ulp",
        },
        "environment": {
            "STRATA_IQ512_FUSED_MIN": "1",
            "STRATA_IQ512_FUSED_MAX": "8",
            "STRATA_IQ512_FUSED_TYPES": "18,21,22",
            "STRATA_POOL_MWAITX": "24000",
            "STRATA_ARENA_MAX_NVME_C": "72.0",
            "STRATA_ARENA_MAX_PAUSE_SEC": "15.0",
            "STRATA_ARENA_CHUNK_SLEEP_MS": "0",
        },
        "thermal_guard": {
            "arena_load_cap_c": 72.0,
            "arena_hysteresis_c": 1.5,
            "arena_max_pause_sec": 15.0,
            "arena_paced_fallback_ms": 25,
            "runtime_soft_pace_c": 80.0,
            "runtime_hard_stop_c": 84.0,
            "cpu_hard_stop_c": 88.0,
            "gpu_hard_stop_c": 82.0,
            "min_mem_available_mib": 2048,
        },
    }


class LaunchProfileSchemaAndValidatorTests(unittest.TestCase):
    def test_schema_draft_2020_12_and_draft_mode_enum(self) -> None:
        self.assertTrue(SCHEMA_PATH.is_file(), f"missing {SCHEMA_PATH}")
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertEqual(schema["$id"], "strata-photon/launch-profile/v1")
        draft_enum = schema["properties"]["server"]["properties"]["draft_mode"]["enum"]
        self.assertEqual(draft_enum, ["auto", "mtp", "dflash2", "off"])

    def test_grounded_reference_profile_emits_conservative_ram_warning(self) -> None:
        # --example-mode without --strict exits 0 with 0 errors and the grounded tight-RAM warning.
        res = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "validate_photon_config.py"),
                str(EXAMPLE_PROFILE),
                "--example-mode",
                "--format",
                "json",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        out = json.loads(res.stdout)
        self.assertEqual(out["errors"], [])
        self.assertGreaterEqual(len(out["warnings"]), 1)
        joined_warns = "\n".join(out["warnings"]).lower()
        self.assertIn("conservative estimate", joined_warns)
        self.assertIn("64", joined_warns)
        self.assertIn("46.84", joined_warns)
        self.assertIn("2048", joined_warns)
        # VRAM on 12 GB RTX 5070 has ~3.44 GiB expert cache room (>= 2.0 GiB) -> no VRAM warning.
        self.assertAlmostEqual(out["hardware_fit"]["vram"]["flash_next_dense_gib"], 4.44, places=2)
        self.assertGreater(out["hardware_fit"]["vram"]["estimated_expert_cache_room_gib"], 2.0)

        # --strict turns the conservative RAM advisory into exit code 1.
        res_strict = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "validate_photon_config.py"),
                str(EXAMPLE_PROFILE),
                "--example-mode",
                "--strict",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_strict.returncode, 1)

    def test_clean_high_headroom_synthetic_profile_passes_strict(self) -> None:
        prof = _make_clean_synthetic_profile()
        with tempfile.TemporaryDirectory(prefix="sp_cfg_") as td:
            p = Path(td) / "clean.json"
            p.write_text(json.dumps(prof, indent=2), encoding="utf-8")
            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "validate_photon_config.py"),
                    str(p),
                    "--example-mode",
                    "--strict",
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            out = json.loads(res.stdout)
            self.assertEqual(out["errors"], [])
            self.assertEqual(out["warnings"], [])

    def test_negative_schema_cli_env_thermal_fit_and_path_cases(self) -> None:
        base = _make_clean_synthetic_profile()

        # 1. Wrong schema version
        c = copy.deepcopy(base)
        c["schema"] = "strata-photon/launch-profile/v99"
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(r["errors"])

        # 2. Extra top-level key
        c = copy.deepcopy(base)
        c["unexpected_key"] = True
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(r["errors"])

        # 3. Disallowed draft_mode: "suffix"
        c = copy.deepcopy(base)
        c["server"]["draft_mode"] = "suffix"
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(r["errors"])

        # 4. Unknown CLI flag --model
        c = copy.deepcopy(base)
        c["engine_cli_example"].extend(["--model", "foo.gguf"])
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(any("--model" in e for e in r["errors"]))

        # 5. --serve with --spec 1 -> ERROR; without --serve with --spec 1 -> WARNING only
        c_serve = copy.deepcopy(base)
        idx = c_serve["engine_cli_example"].index("--spec")
        c_serve["engine_cli_example"][idx + 1] = "1"
        r_serve = vpc.validate_profile(c_serve, example_mode=True)
        self.assertTrue(any("--spec" in e for e in r_serve["errors"]))

        c_noserve = copy.deepcopy(c_serve)
        c_noserve["engine_cli_example"].remove("--serve")
        r_noserve = vpc.validate_profile(c_noserve, example_mode=True)
        self.assertEqual(r_noserve["errors"], [])
        self.assertTrue(any("--spec" in w for w in r_noserve["warnings"]))

        # 6. Each missing --serve flag produces its own distinct reason (F4)
        for missing_flag, expected_reason in (
            ("--prefill", "11439"),
            ("--native", "1329"),
            ("--max-context", "4096"),
        ):
            c_miss = copy.deepcopy(base)
            fi = c_miss["engine_cli_example"].index(missing_flag)
            del c_miss["engine_cli_example"][fi : fi + 2]
            r_miss = vpc.validate_profile(c_miss, example_mode=True)
            self.assertTrue(
                any(missing_flag in e and expected_reason in e for e in r_miss["errors"]),
                f"expected distinct reason {expected_reason!r} for missing {missing_flag}: {r_miss['errors']}",
            )

        # 7. --max-context != server.ctx_len
        c = copy.deepcopy(base)
        ci = c["engine_cli_example"].index("--max-context")
        c["engine_cli_example"][ci + 1] = "65536"
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(any("--max-context" in e for e in r["errors"]))

        # 8. Unregistered STRATA_FAKE_KNOB
        c = copy.deepcopy(base)
        c["environment"]["STRATA_FAKE_KNOB"] = "1"
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(any("STRATA_FAKE_KNOB" in e for e in r["errors"]))

        # 9. STRATA_ARENA_MAX_NVME_C mismatch
        c = copy.deepcopy(base)
        c["environment"]["STRATA_ARENA_MAX_NVME_C"] = "67.5"
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(any("STRATA_ARENA_MAX_NVME_C" in e for e in r["errors"]))

        # 10. Inverted fused range
        c = copy.deepcopy(base)
        c["environment"]["STRATA_IQ512_FUSED_MIN"] = "8"
        c["environment"]["STRATA_IQ512_FUSED_MAX"] = "2"
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(any("STRATA_IQ512_FUSED_MIN" in e for e in r["errors"]))

        # 11. Invalid fused type 99
        c = copy.deepcopy(base)
        c["environment"]["STRATA_IQ512_FUSED_TYPES"] = "18,99"
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(any("99" in e for e in r["errors"]))

        # 12. Inverted thermal thresholds
        c = copy.deepcopy(base)
        c["thermal_guard"]["runtime_soft_pace_c"] = 86.0
        c["thermal_guard"]["runtime_hard_stop_c"] = 84.0
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(any("runtime_soft_pace_c" in e for e in r["errors"]))

        # 13. 62.5 GiB arena on 64 GB RAM (62.5 + 2.0 >= 64.0) -> RAM error
        c = copy.deepcopy(base)
        c["hardware_profile"]["ram_gib"] = 64
        c["model"]["expert_arena_gib"] = 62.5
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(any("RAM" in e for e in r["errors"]))

        # 14. 4 GB GPU -> VRAM error (< 5.0 GiB MIN_CARD_GB)
        c = copy.deepcopy(base)
        c["hardware_profile"]["vram_gib"] = 4.0
        c["hardware_profile"]["gpu"] = "4 GB Small GPU"
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(any("VRAM" in e for e in r["errors"]))

        # 15. Absolute user home path in --example-mode -> error
        c = copy.deepcopy(base)
        c["model"]["gguf_path"] = "/home/example/model.gguf"
        r = vpc.validate_profile(c, example_mode=True)
        self.assertTrue(any("/home/" in e for e in r["errors"]))

        # 16. Non-loopback bind_host -> warning (fails --strict)
        c = copy.deepcopy(base)
        c["server"]["bind_host"] = "0.0.0.0"
        r = vpc.validate_profile(c, example_mode=True)
        self.assertEqual(r["errors"], [])
        self.assertTrue(any("bind_host" in w for w in r["warnings"]))

    def test_m3_backend_inference_word_boundary_arc_detection(self) -> None:
        base = _make_clean_synthetic_profile()
        del base["hardware_profile"]["backend"]

        cases = [
            ("24 GB RTX 4090 (Ada Lovelace architecture)", "cuda", 250),
            ("32 GB AMD Instinct MI100 (Arcturus)", "hip", 250),
            ("16 GB Example Search GPU", "cuda", 250),
            ("12 GB RTX 5070 (GDDR7, sm_120)", "cuda", 250),
            ("8 GB Intel Arc A750", "sycl", 471),
            ("12 GB Arc B580", "sycl", 471),
            ("Apple M4 Max 64 GB", "metal", 250),
        ]
        for gpu_str, exp_backend, exp_gap in cases:
            c = copy.deepcopy(base)
            c["hardware_profile"]["gpu"] = gpu_str
            c["hardware_profile"]["vram_gib"] = 24
            r = vpc.validate_profile(c, example_mode=True)
            self.assertEqual(r["hardware_fit"]["backend_inferred"], exp_backend, gpu_str)
            self.assertEqual(r["hardware_fit"]["vram"]["driver_gap_mib"], exp_gap, gpu_str)

    def test_readme_subsection_3_present(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("configs/launch-profile.schema.json", readme)
        self.assertIn("tools/validate_photon_config.py", readme)
        self.assertIn("conservative estimate", readme.lower())


if __name__ == "__main__":
    unittest.main()
