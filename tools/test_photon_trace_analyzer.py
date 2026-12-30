"""Offline tests for tools/photon_trace_analyzer.py.

    pytest tools/test_photon_trace_analyzer.py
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

import photon_trace_analyzer as pta  # noqa: E402


class TraceParserAndAnalyticsTests(unittest.TestCase):
    def test_cross_format_parser_parity_and_cancelled_tristate(self) -> None:
        # Identical underlying request represented across all 4 formats:
        # prompt=10000, reused=4000, read=6000, read_ms=2000.0 (3000.0 tok/s),
        # gen=200, decode_ms=2500.0 (80.0 tok/s), total_ms=4500.0.
        fmt_a = [
            "strata serve: startup info ignored",
            "strata serve: prompt 10000 tokens = 4000 reused + 6000 read in 2000 ms (3000.0 tok/s), "
            "200 generated in 2500 ms (80.0 tok/s), drafts accepted 136 of 200, 4 checkpoints",
            "strata serve: prompt 102179 tokens = 4000 reused + 12288 of 98179 read in 4000 ms (3072.0 tok/s), "
            "0 generated in 0 ms (0.0 tok/s), drafts accepted 0 of 0, 2 checkpoints (cancelled)",
        ]
        fmt_b = [
            "[strata] request prompt 10000 cached 4000 output 200 prompt_read 2000 ms total 4500 ms "
            "prefill 3000.0 tok/s decode 80.0 tok/s",
        ]
        fmt_c = [
            "RESUME 4000",
            "PP 7000 10000 1000.0 3000.0",
            "PP 10000 10000 2000.0 3000.0",
            "DONE 200 10000 2000.0 2500.0 stop 136 200 4000 500 600 10 0 0.0 6000 0 chunk=6000 experts_streamed=120",
            "RESUME 4000",
            "DONE 0 102179 4000.0 0.0 cancel 0 0 4000 0 0 0 0 0.0 12288 0 chunk=8192 experts_streamed=80",
        ]
        fmt_d = [
            json.dumps(
                {
                    "prompt_tokens": 10000,
                    "reused_tokens": 4000,
                    "read_tokens": 6000,
                    "read_ms": 2000.0,
                    "gen_tokens": 200,
                    "decode_ms": 2500.0,
                    "draft_accepted": 136,
                    "draft_offered": 200,
                    "cancelled": False,
                }
            ),
            json.dumps(
                {
                    "prompt_tokens": 102179,
                    "reused_tokens": 4000,
                    "read_tokens": 12288,
                    "read_ms": 4000.0,
                    "gen_tokens": 0,
                    "decode_ms": 0.0,
                    "draft_accepted": 0,
                    "draft_offered": 0,
                    "cancelled": True,
                }
            ),
        ]

        ra, ua = pta.parse_trace_lines(fmt_a)
        rb, ub = pta.parse_trace_lines(fmt_b)
        rc, uc = pta.parse_trace_lines(fmt_c)
        rd, ud = pta.parse_trace_lines(fmt_d)

        self.assertEqual(ua, 1)
        self.assertEqual(ub, 0)
        self.assertEqual(uc, 0)
        self.assertEqual(ud, 0)
        self.assertEqual(len(ra), 2)
        self.assertEqual(len(rb), 1)
        self.assertEqual(len(rc), 2)
        self.assertEqual(len(rd), 2)

        # Compare shared numeric fields on record 0 across all 4 formats.
        shared = (
            "prompt_tokens",
            "reused_tokens",
            "read_tokens",
            "read_ms",
            "prefill_tok_s",
            "gen_tokens",
            "decode_ms",
            "decode_tok_s",
        )
        for other in (rb[0], rc[0], rd[0]):
            for field in shared:
                self.assertAlmostEqual(
                    getattr(ra[0], field),
                    getattr(other, field),
                    places=3,
                    msg=f"field {field} mismatch between Format A and {other.source_format}",
                )

        # Tri-state cancelled contract: bool for A/C/D, None for B.
        self.assertIs(ra[0].cancelled, False)
        self.assertIs(ra[1].cancelled, True)
        self.assertEqual(ra[1].read_tokens, 12288)
        self.assertEqual(ra[1].fresh_tokens, 98179)
        self.assertIs(rb[0].cancelled, None)
        self.assertIs(rc[0].cancelled, False)
        self.assertIs(rc[1].cancelled, True)
        self.assertEqual(rc[0].chunk_tokens, 6000)
        self.assertEqual(rc[0].experts_streamed, 120)
        self.assertEqual(len(rc[0].pp_chunks), 2)
        self.assertIs(rd[0].cancelled, False)
        self.assertIs(rd[1].cancelled, True)

    def test_nearest_rank_quantiles_and_cancellation_accounting(self) -> None:
        # Even n=4 long-prompt speeds: [1000, 2000, 3000, 4000]
        # median_lower = xs[(4-1)//2] = xs[1] = 2000; median_midpoint = (2000+3000)/2 = 2500.
        records = [
            pta.TraceRecord(prompt_tokens=6000, reused_tokens=0, read_tokens=6000, read_ms=6000.0,
                            prefill_tok_s=1000.0, gen_tokens=200, decode_ms=2500.0, decode_tok_s=80.0,
                            draft_accepted=100, draft_offered=150, cancelled=False),
            pta.TraceRecord(prompt_tokens=8000, reused_tokens=2000, read_tokens=6000, read_ms=3000.0,
                            prefill_tok_s=2000.0, gen_tokens=200, decode_ms=2000.0, decode_tok_s=100.0,
                            draft_accepted=140, draft_offered=200, cancelled=False),
            pta.TraceRecord(prompt_tokens=10000, reused_tokens=4000, read_tokens=6000, read_ms=2000.0,
                            prefill_tok_s=3000.0, gen_tokens=200, decode_ms=2222.2, decode_tok_s=90.0,
                            draft_accepted=60, draft_offered=100, cancelled=False),
            pta.TraceRecord(prompt_tokens=12000, reused_tokens=6000, read_tokens=6000, read_ms=1500.0,
                            prefill_tok_s=4000.0, gen_tokens=10, decode_ms=125.0, decode_tok_s=80.0,
                            draft_accepted=0, draft_offered=0, cancelled=False),
            # Cancelled record with huge prefill rate (must NOT pollute default quantiles):
            pta.TraceRecord(prompt_tokens=20000, reused_tokens=0, read_tokens=12288, read_ms=1000.0,
                            prefill_tok_s=12288.0, gen_tokens=0, decode_ms=0.0, decode_tok_s=0.0,
                            cancelled=True),
            # Zero-gen non-cancelled record:
            pta.TraceRecord(prompt_tokens=500, reused_tokens=0, read_tokens=500, read_ms=250.0,
                            prefill_tok_s=2000.0, gen_tokens=0, decode_ms=0.0, decode_tok_s=0.0,
                            cancelled=False),
        ]

        rep = pta.analyze_records(records)
        counts = rep["counts"]
        self.assertEqual(counts["completed_requests"], 4)
        self.assertEqual(counts["cancelled_requests"], 1)
        self.assertEqual(counts["zero_gen_requests"], 1)
        self.assertEqual(counts["total_parsed_records"], 6)
        self.assertEqual(counts["cancelled_read_tokens"], 12288)

        lp = rep["long_prompt_tok_s"]
        self.assertEqual(lp["n"], 4)
        self.assertAlmostEqual(lp["min"], 1000.0)
        self.assertAlmostEqual(lp["p10"], 1000.0)
        self.assertAlmostEqual(lp["median_lower"], 2000.0)
        self.assertAlmostEqual(lp["median_midpoint"], 2500.0)
        self.assertAlmostEqual(lp["p90"], 4000.0)
        self.assertAlmostEqual(lp["p95"], 4000.0)
        self.assertAlmostEqual(lp["max"], 4000.0)

        # Odd n=3 decode speeds (gen >= 128): [80, 90, 100] -> median_lower == median_midpoint == 90.
        dec = rep["decode_tok_s"]
        self.assertEqual(dec["n"], 3)
        self.assertAlmostEqual(dec["median_lower"], 90.0)
        self.assertAlmostEqual(dec["median_midpoint"], 90.0)

        # Aggregate MTP: (100 + 140 + 60) / (150 + 200 + 100) = 300 / 450.
        mtp = rep["mtp_acceptance"]
        self.assertEqual(mtp["accepted"], 300)
        self.assertEqual(mtp["offered"], 450)
        self.assertAlmostEqual(mtp["rate"], 300.0 / 450.0, places=6)

        # Prefix hit rate on completed requests: reused = 12000, prompt = 36000 -> 1/3; 3 of 4 requests warm.
        ph = rep["prefix_hit"]
        self.assertAlmostEqual(ph["token_prefix_hit_rate"], 12000.0 / 36000.0, places=6)
        self.assertAlmostEqual(ph["request_prefix_hit_rate"], 0.75, places=6)

        # Opt-in --include-cancelled includes the cancelled 12288 read in long_prompt_tok_s.
        rep_inc = pta.analyze_records(records, include_cancelled=True)
        self.assertEqual(rep_inc["long_prompt_tok_s"]["n"], 5)
        self.assertAlmostEqual(rep_inc["long_prompt_tok_s"]["max"], 12288.0)

    def test_equal_cut_rule_header_parity(self) -> None:
        hdr = (ROOT / "include" / "strata" / "prefill" / "equal_cut_rule.hpp").read_text(encoding="utf-8")
        m_min = re.search(r"kEqualMinChunk\s*=\s*(\d+)", hdr)
        m_min2 = re.search(r"kEqualMinChunk2\s*=\s*(\d+)", hdr)
        m_app = re.search(r"kEqualMinApplies\s*=\s*(\d+)", hdr)
        self.assertIsNotNone(m_min)
        self.assertIsNotNone(m_min2)
        self.assertIsNotNone(m_app)
        self.assertEqual(pta.K_EQUAL_MIN_CHUNK, int(m_min.group(1)))
        self.assertEqual(pta.K_EQUAL_MIN_CHUNK2, int(m_min2.group(1)))
        self.assertEqual(pta.K_EQUAL_MIN_APPLIES, int(m_app.group(1)))

        # Grounded edge cases from include/strata/prefill/equal_cut_rule.hpp & plan.md:224.
        self.assertEqual(pta.equal_chunk(10799, 8192, 1024), 5400)
        self.assertEqual(pta.declined_equal(10799, 8192, 1024), 0)

        self.assertEqual(pta.equal_chunk(8279, 8192, 1024), 8192)
        self.assertEqual(pta.declined_equal(8279, 8192, 1024), 4140)

        self.assertEqual(pta.equal_chunk(16884, 8192, 1024), 8192)
        self.assertEqual(pta.declined_equal(16884, 8192, 1024), 5628)

        self.assertEqual(pta.equal_chunk(20931, 10240, 1024), 6977)
        self.assertEqual(pta.chunk_count(20931, 6977), 3)
        self.assertEqual(pta.today_chunk(20931, 10240), 10240)
        self.assertEqual(pta.opt_in_chunk(20931, 10240, 1024), 10240)  # last chunk 451 < floor 1024

    def test_conv_cache_eviction_and_spread_parity(self) -> None:
        # Reproduce src/program/conv_cache_test.cpp:58-68 verbatim.
        end = 9525 + 200 * 1000
        lru6 = pta.reuse_after_edit(False, 9525, 1000, 200, 6, 6000)
        spread6 = pta.reuse_after_edit(True, 9525, 1000, 200, 6, 6000)
        self.assertEqual(lru6, 9525)
        self.assertLess(end - spread6, 4 * 6000)
        spread42 = pta.reuse_after_edit(True, 9525, 1000, 200, 6, 42000)
        self.assertLess(end - spread42, 4 * 42000)
        self.assertEqual(pta.reuse_after_edit(True, 9525, 1000, 200, 6, 500), end - 1000)

        # Tail and pinned cases matching src/program/conv_cache_test.cpp:111-135.
        st = [1, 2, 3, 4, 5, 6, 7]
        self.assertEqual(pta.eviction_victim(st, 6, [False, False, False, True, False, False, False]), 3)
        self.assertEqual(pta.eviction_victim(st, 6, [False, False, False, False, False, False, True]), 1)
        self.assertEqual(pta.eviction_victim(st, 6, [True, False, False, False, False, False, False]), 1)

        st2 = [1, 2, 30, 4, 5, 6, 7]
        self.assertEqual(pta.eviction_victim(st2, 6, None, [False, True, False, False, False, False, False]), 3)
        pin2 = [False, True, False, True, False, False, False]
        self.assertEqual(pta.eviction_victim(st2, 6, None, pin2), 4)
        tail3 = [False, False, False, True, False, False, False]
        self.assertEqual(pta.eviction_victim(st2, 6, tail3, pin2), 4)
        self.assertEqual(pta.eviction_victim([1, 9, 3, 5], 4, None, [False, True, True, True]), 2)
        self.assertEqual(pta.eviction_victim([1, 9, 3, 5], 1, None, [False, True, True, True]), 0)

    def test_cli_subprocess_and_readme_subsection_2(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sp_trace_") as td:
            log = Path(td) / "synthetic.log"
            log.write_text(
                "\n".join(
                    [
                        "strata serve: prompt 10800 tokens = 0 reused + 10800 read in 4000 ms (2700.0 tok/s), "
                        "256 generated in 3200 ms (80.0 tok/s), drafts accepted 170 of 250, 2 checkpoints",
                        "strata serve: prompt 12000 tokens = 10800 reused + 1200 read in 500 ms (2400.0 tok/s), "
                        "180 generated in 2250 ms (80.0 tok/s), drafts accepted 120 of 180, 3 checkpoints",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            res_json = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "photon_trace_analyzer.py"),
                    str(log),
                    "--cut",
                    "compare",
                    "--cache-replay",
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_json.returncode, 0, res_json.stderr)
            out = json.loads(res_json.stdout)
            self.assertEqual(out["chunk_model_scope"], "pure_equal_cut_rule_arithmetic_only")
            self.assertEqual(out["counts"]["completed_requests"], 2)
            self.assertIn("chunk_simulation", out)
            self.assertIn("cache_replay", out)

            res_text = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "photon_trace_analyzer.py"),
                    str(log),
                    "--cut",
                    "compare",
                    "--format",
                    "text",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_text.returncode, 0, res_text.stderr)
            self.assertIn("pure_equal_cut_rule_arithmetic_only", res_text.stdout)

            empty = Path(td) / "empty.log"
            empty.write_text("unrelated line only\n", encoding="utf-8")
            res_empty = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "photon_trace_analyzer.py"), str(empty)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_empty.returncode, 0)

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("tools/photon_trace_analyzer.py", readme)
        self.assertIn("equal_cut_rule.hpp", readme)
        self.assertIn("conv_cache.hpp", readme)

    def test_m4_malformed_numbers_and_cli_args_handled_gracefully(self) -> None:
        huge_int = "9" * 5000
        malformed_lines = [
            # Valid line mixed in so we confirm parser recovers and keeps valid rows.
            "strata serve: prompt 1000 tokens = 200 reused + 800 read in 400 ms (2000.0 tok/s), "
            "50 generated in 500 ms (100.0 tok/s), drafts accepted 30 of 50, 2 checkpoints",
            # Format C DONE with malformed chunk=--5 and unicode superscript chunk=²
            "DONE 50 1000 400.0 500.0 stop 30 50 200 0 0 0 0 0.0 800 0 chunk=--5 experts_streamed=10",
            "DONE 50 1000 400.0 500.0 stop 30 50 200 0 0 0 0 0.0 800 0 chunk=\u00b2 experts_streamed=10",
            # Multi-dot floats in Format A, Format B, and Format C PP
            "strata serve: prompt 1000 tokens = 0 reused + 1000 read in 1.2.3 ms (2000.0 tok/s), "
            "50 generated in 500 ms (100.0 tok/s)",
            "[strata] request prompt 1000 cached 0 output 50 prompt_read 1.2.3 ms total 500 ms "
            "prefill 2000.0 tok/s decode 100.0 tok/s",
            "PP 500 1000 1.2.3 2000.0",
            # Infinity / NaN in JSONL numeric fields
            '{"prompt_tokens": Infinity, "reused_tokens": 0, "read_ms": 100.0, "gen_tokens": 10, "decode_ms": 100.0}',
            '{"prompt_tokens": 1000, "reused_tokens": 0, "read_ms": NaN, "gen_tokens": 10, "decode_ms": 100.0}',
            # 5000-digit integer (exceeds Python int_max_str_digits=4300) in Format A and JSONL
            f"strata serve: prompt {huge_int} tokens = 0 reused + 100 read in 10 ms (1000.0 tok/s), "
            "10 generated in 100 ms (100.0 tok/s)",
            f'{{"prompt_tokens": {huge_int}, "reused_tokens": 0, "read_ms": 10.0, "gen_tokens": 10, "decode_ms": 100.0}}',
        ]
        recs, unmatched = pta.parse_trace_lines(malformed_lines)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].prompt_tokens, 1000)
        self.assertEqual(unmatched, len(malformed_lines) - 1)

        with tempfile.TemporaryDirectory(prefix="sp_trace_m4_") as td:
            log = Path(td) / "valid.log"
            log.write_text(malformed_lines[0] + "\n", encoding="utf-8")

            # --pin-prefix abc -> clean CLI error (exit 2), no Python traceback.
            res_pin = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "photon_trace_analyzer.py"), str(log), "--pin-prefix", "abc"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_pin.returncode, 2)
            self.assertNotIn("Traceback", res_pin.stderr)
            self.assertIn("--pin-prefix", res_pin.stderr)

            # --cache-slots -3 and 0 -> clean CLI error (exit 2), no IndexError traceback.
            for bad_slots in ("-3", "0"):
                res_slots = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "tools" / "photon_trace_analyzer.py"),
                        str(log),
                        "--cache-replay",
                        "--cache-slots",
                        bad_slots,
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res_slots.returncode, 2, bad_slots)
                self.assertNotIn("Traceback", res_slots.stderr)
                self.assertIn("--cache-slots", res_slots.stderr)


if __name__ == "__main__":
    unittest.main()
