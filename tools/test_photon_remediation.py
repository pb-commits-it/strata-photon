"""Regression tests for Strata Photon launcher, SVGs, parity coverage, CET note,
NVMe pacer fallback observability, LF hygiene, and embedded font compliance.

    pytest tools/test_photon_remediation.py
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

IBM_PLEX_MONO_400_SHA256 = "ba204497f16b6d334cee9d1e963a831b73e3a56e1d6300a8489d18df7214b350"
IBM_PLEX_MONO_400_BYTES = 49248
IBM_PLEX_MONO_500_SHA256 = "33faf307fa6031fb4062276d7320a6d632de890cbb347576fd80cfa01077bc25"
IBM_PLEX_MONO_500_BYTES = 50400

SVG_PATHS = (
    ROOT / "assets" / "strata-photon-architecture.svg",
    ROOT / "assets" / "strata-photon-architecture-dark.svg",
)


def parse_generate_cpp_flags() -> set[str]:
    """Extract every --flag explicitly accepted by src/program/generate.cpp's CLI parser."""
    src = (ROOT / "src" / "program" / "generate.cpp").read_text(encoding="utf-8")
    start = src.index("const std::string a = argv[i];")
    end = src.index('std::fprintf(stderr, "unknown argument: %s\\n"', start)
    block = src[start:end]
    return set(re.findall(r'\ba\s*==\s*"(--[a-z0-9-]+)"', block))


def extract_woff2_entries(svg_text: str) -> list[tuple[str, str, str, bytes]]:
    pat = (
        r'font-family:"([^"]+)";font-weight:(\d+);font-style:([^;]+);'
        r'src:url\("data:font/woff2;base64,([A-Za-z0-9+/=]+)"\)'
    )
    out: list[tuple[str, str, str, bytes]] = []
    for m in re.finditer(pat, svg_text):
        fam, weight, style, b64 = m.groups()
        out.append((fam, weight, style, base64.b64decode(b64)))
    return out


class LaunchScriptTests(unittest.TestCase):
    def test_launch_script_flags_match_generate_cpp(self) -> None:
        valid_flags = parse_generate_cpp_flags()
        for expected in ("--native", "--pack", "--max-context", "--serve"):
            self.assertIn(expected, valid_flags)
        for invalid in ("--model", "--ctx", "--host", "--port"):
            self.assertNotIn(invalid, valid_flags)

        script = ROOT / "configs" / "start-strata-photon.example.sh"
        syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        cfg = json.loads((ROOT / "configs" / "strata-q8g-128k-lossless.example.json").read_text(encoding="utf-8"))
        self.assertIn("engine_cli_example", cfg)
        cli_example = cfg["engine_cli_example"]
        self.assertIsInstance(cli_example, list)
        for tok in cli_example:
            if isinstance(tok, str) and tok.startswith("--"):
                self.assertIn(tok, valid_flags, f"invalid flag in example json: {tok}")
        for req in ("--native", "--pack", "--max-context", "--serve"):
            self.assertIn(req, cli_example)

        with tempfile.TemporaryDirectory(prefix="sp_launch_") as td:
            tmp = Path(td)
            capture = tmp / "captured.json"
            stub = tmp / "strata_stub.py"
            stub.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                f"out = {str(capture)!r}\n"
                "with open(out, 'w', encoding='utf-8') as f:\n"
                "    json.dump({'argv': sys.argv[1:], 'env': dict(os.environ)}, f)\n",
                encoding="utf-8",
            )
            stub.chmod(stub.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

            gguf = tmp / "model.gguf"
            gguf.write_bytes(b"GGUF")
            pack_dir = tmp / "pack"
            pack_dir.mkdir()

            base_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "STRATA_BIN": str(stub),
                "STRATA_MODEL_GGUF": str(gguf),
                "STRATA_PACK_DIR": str(pack_dir),
            }
            res = subprocess.run(["bash", str(script)], env=base_env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)

            got = json.loads(capture.read_text(encoding="utf-8"))
            argv = got["argv"]
            emitted_flags = [a for a in argv if a.startswith("--")]
            for flag in emitted_flags:
                self.assertIn(flag, valid_flags, f"launcher passed unknown strata flag: {flag}")
            for bad in ("--model", "--ctx", "--host", "--port"):
                self.assertNotIn(bad, argv)
            for req in ("--native", "--max-context", "--serve", "--pack"):
                self.assertIn(req, argv)
            self.assertEqual(argv[argv.index("--native") + 1], str(gguf))
            self.assertEqual(argv[argv.index("--pack") + 1], str(pack_dir))
            self.assertEqual(argv[argv.index("--max-context") + 1], "131072")

            for key, expected_val in cfg["environment"].items():
                self.assertEqual(got["env"].get(key), expected_val, f"env mismatch for {key}")

            # Empty STRATA_PACK_DIR omits --pack cleanly.
            capture.unlink()
            env_no_pack = dict(base_env, STRATA_PACK_DIR="")
            res2 = subprocess.run(["bash", str(script)], env=env_no_pack, capture_output=True, text=True)
            self.assertEqual(res2.returncode, 0, res2.stderr)
            got2 = json.loads(capture.read_text(encoding="utf-8"))
            self.assertNotIn("--pack", got2["argv"])

            # Non-existent STRATA_PACK_DIR fails cleanly.
            env_bad_pack = dict(base_env, STRATA_PACK_DIR=str(tmp / "missing-pack"))
            res3 = subprocess.run(["bash", str(script)], env=env_bad_pack, capture_output=True, text=True)
            self.assertNotEqual(res3.returncode, 0)
            self.assertIn("STRATA_PACK_DIR", res3.stderr)

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("strata --serve", readme)
        self.assertIn("python3 -m serve.server --engine strata --config", readme)


class SvgAndAttributionTests(unittest.TestCase):
    def test_svgs_xml_validity_light_dark_parity_and_provenance(self) -> None:
        text_snapshots: list[list[tuple[str, str, str, str]]] = []
        for path in SVG_PATHS:
            raw = path.read_text(encoding="utf-8")

            # Strict XML 1.0 section 2.5 comment rule: no '--' inside comments and no trailing '-'.
            for cm in re.finditer(r"<!--(.*?)-->", raw, re.DOTALL):
                body = cm.group(1)
                self.assertNotIn("--", body, f"illegal '--' in XML comment in {path.name}")
                self.assertFalse(body.endswith("-"), f"XML comment ends with '-' in {path.name}")

            root = ET.fromstring(raw)

            # Zero external network URLs inside <style>, <image>, or href/xlink:href attributes.
            for elem in root.iter():
                local = elem.tag.split("}")[-1]
                if local == "style" and elem.text:
                    urls = re.findall(r"url\(\s*['\"]?([^)'\"]+)", elem.text)
                    for u in urls:
                        self.assertTrue(
                            u.startswith("data:font/woff2;base64,"),
                            f"non-data-URI url() in <style> of {path.name}: {u[:60]}",
                        )
                    stripped = re.sub(r'url\("data:font/woff2;base64,[A-Za-z0-9+/=]+"\)' , 'url("DATA")', elem.text)
                    self.assertNotRegex(stripped, r"(?:https?:|//|@import)", f"external ref in <style> of {path.name}")
                if local == "image":
                    self.fail(f"unexpected <image> element in {path.name}")
                for attr, val in elem.attrib.items():
                    if attr == "href" or attr.endswith("}href"):
                        self.assertFalse(
                            val.startswith(("http://", "https://", "//")),
                            f"external href in {path.name}: {val}",
                        )

            # Provenance caveat present in <desc> and callout text; old label replaced.
            desc_el = root.find("{http://www.w3.org/2000/svg}desc")
            self.assertIsNotNone(desc_el, f"missing <desc> in {path.name}")
            desc_text = (desc_el.text or "").lower()
            self.assertIn("another developer", desc_text)
            self.assertIn("unpublished", desc_text)
            self.assertIn("cpu-verified", desc_text)

            all_text = "\n".join(
                (el.text or "")
                for el in root.iter()
                if el.tag.split("}")[-1] == "text"
            )
            self.assertNotIn("0.23.0 Photon log", all_text)
            self.assertIn("0.23.0 testbed", all_text)
            self.assertIn("another developer", all_text.lower())
            self.assertIn("unpublished", all_text.lower())
            self.assertIn("cpu-verified", all_text.lower())
            self.assertNotIn("DRAWN P.E.B.", all_text)
            self.assertIn("BY PB-COMMITS-IT", all_text)

            # Snapshot non-style text elements (tag, x, y, text) for light/dark parity.
            snap = [
                (
                    el.tag.split("}")[-1],
                    el.attrib.get("x", ""),
                    el.attrib.get("y", ""),
                    (el.text or "").strip(),
                )
                for el in root.iter()
                if el.tag.split("}")[-1] in ("title", "desc", "text", "metadata")
            ]
            text_snapshots.append(snap)

        self.assertEqual(text_snapshots[0], text_snapshots[1], "light and dark SVG text elements diverged")

    def test_unsubstantiated_handle_removed(self) -> None:
        targets = [
            ROOT / "README.md",
            ROOT / "benchmarks" / "RESULTS.md",
            *SVG_PATHS,
        ]
        for p in targets:
            content = p.read_text(encoding="utf-8")
            self.assertNotIn("coldniko", content.lower(), f"unexpected handle in {p}")
        for md in (ROOT / "README.md", ROOT / "benchmarks" / "RESULTS.md"):
            self.assertIn("https://github.com/Niko1221", md.read_text(encoding="utf-8"))


class ParityAndCtestDocsTests(unittest.TestCase):
    def test_zen5_parity_covers_widths_1_to_12(self) -> None:
        parity_cpp = (ROOT / "tests" / "core" / "zen5_iq_gu_parity_test.cpp").read_text(encoding="utf-8")
        m_widths = re.search(r"constexpr\s+int\s+widths\[\]\s*=\s*\{([^}]+)\}", parity_cpp)
        self.assertIsNotNone(m_widths)
        widths = [int(x.strip()) for x in m_widths.group(1).split(",") if x.strip()]
        self.assertEqual(widths, list(range(1, 13)))

        m_native = re.search(r"for\s*\(\s*const\s+int\s+nt\s*:\s*\{([^}]+)\}\s*\)", parity_cpp)
        self.assertIsNotNone(m_native)
        native_widths = [int(x.strip()) for x in m_native.group(1).split(",") if x.strip()]
        self.assertEqual(native_widths, list(range(1, 9)))

        native_cpp = (ROOT / "src" / "kernels" / "cpu" / "native_expert.cpp").read_text(encoding="utf-8")
        fn_start = native_cpp.index("bool iq512f_ok(int type)")
        fn_body = native_cpp[fn_start : fn_start + 1500]
        m_startup = re.search(r"constexpr\s+int\s+widths\[\]\s*=\s*\{([^}]+)\}", fn_body)
        self.assertIsNotNone(m_startup)
        startup_widths = [int(x.strip()) for x in m_startup.group(1).split(",") if x.strip()]
        self.assertEqual(startup_widths, list(range(1, 13)))

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("nt = 1..12", readme)

    def test_ctest_skip_reasons_and_timeout_documented(self) -> None:
        for rel in ("README.md", "benchmarks/RESULTS.md"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("requiring local GGUF weights", text, f"stale skip claim in {rel}")
            for token in (
                "148",
                "154",
                "pack/full/experts.bin",
                "expert_parity",
                "pool_test",
                "native_hadamard_test",
                "tq_cpu_parity",
                "tq_cpu_parity_avx2",
                "io_priority_test",
                "routed_stream_test",
                "--timeout 300",
            ):
                self.assertIn(token, text, f"missing '{token}' in {rel}")


class AssemblyCetAndSkip77Tests(unittest.TestCase):
    def test_zen5_asm_cet_note_and_endbr64(self) -> None:
        asm_path = ROOT / "src" / "kernels" / "cpu" / "zen5_iq_asm.S"
        asm_src = asm_path.read_text(encoding="utf-8")
        self.assertRegex(
            asm_src,
            r"zen5_iq_gu_2r_nb_nt1_4_asm:\s*\n(?:\s*//[^\n]*\n)*\s*endbr64\b",
        )
        self.assertIn('.pushsection ".note.gnu.property", "a"', asm_src)
        self.assertIn("0xc0000002", asm_src)
        self.assertIn("0x3", asm_src)

        if platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64"):
            if all(shutil.which(t) for t in ("g++", "readelf", "objdump")):
                with tempfile.TemporaryDirectory(prefix="sp_cet_") as td:
                    obj = Path(td) / "zen5_iq_asm.S.o"
                    subprocess.run(["g++", "-c", str(asm_path), "-o", str(obj)], check=True)
                    notes = subprocess.check_output(["readelf", "-n", str(obj)], text=True)
                    self.assertIn("NT_GNU_PROPERTY_TYPE_0", notes)
                    self.assertRegex(notes, r"x86 feature:\s*IBT,\s*SHSTK")

                    dis = subprocess.check_output(["objdump", "-d", str(obj)], text=True)
                    m_fn = re.search(r"<zen5_iq_gu_2r_nb_nt1_4_asm>:\s*\n\s*[0-9a-f]+:\s+[^\n]*\bendbr64\b", dis)
                    self.assertIsNotNone(m_fn, "endbr64 missing at zen5_iq_gu_2r_nb_nt1_4_asm entry")

                    guard = subprocess.run(
                        [shutil.which("python3") or "python3", str(ROOT / "tools" / "check_isa_guard.py"), str(obj)],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(guard.returncode, 0, guard.stdout + guard.stderr)

    def test_avx512_parity_skip_return_code_77(self) -> None:
        parity_cpp = (ROOT / "tests" / "core" / "zen5_iq_gu_parity_test.cpp").read_text(encoding="utf-8")
        self.assertIn("!cpu::cpu_avx512_ok() || !cpu::iq512f_supported(18)", parity_cpp)
        self.assertIn("return g_fail == 0 ? 77 : 1;", parity_cpp)

        cpu_cmake = (ROOT / "cmake" / "backends" / "cpu.cmake").read_text(encoding="utf-8")
        self.assertRegex(
            cpu_cmake,
            r"set_tests_properties\(\s*zen5_iq_gu_parity_test\s+zen5_iq_gu_parity_test_no_asm\s+"
            r"zen5_iq_gu_parity_test_no_vbmi[\s\S]*?SKIP_RETURN_CODE\s+77\s*\)",
        )

        built_bin = ROOT / "build" / "cpu-check-native" / "zen5_iq_gu_parity_test"
        if built_bin.is_file() and os.access(built_bin, os.X_OK):
            env = dict(os.environ, STRATA_FORCE_AVX2="1")
            res = subprocess.run([str(built_bin)], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 77, res.stdout + res.stderr)
            self.assertIn("SKIP", res.stdout)


class NvmePacerFallbackAndHygieneTests(unittest.TestCase):
    def test_nvme_pacer_fallback_observability_and_docs(self) -> None:
        hdr = (ROOT / "include" / "strata" / "core" / "nvme_pacer.hpp").read_text(encoding="utf-8")
        self.assertIn("used_all_nvme_fallback", hdr)
        self.assertIn("sys_dev_block_root", hdr)
        self.assertIn("STRATA_ARENA_MAX_NVME_C=0", hdr)

        for rel in ("README.md", "benchmarks/RESULTS.md", "data/settings-register.json"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("STRATA_ARENA_MAX_NVME_C=0", text, f"missing opt-out note in {rel}")
            self.assertIn("dm-crypt", text, f"missing stacked-device fallback note in {rel}")

    def test_check_isa_guard_lf_only(self) -> None:
        data = (ROOT / "tools" / "check_isa_guard.py").read_bytes()
        self.assertNotIn(b"\r\n", data, "CRLF line endings found in tools/check_isa_guard.py")


class FontLicenseComplianceTests(unittest.TestCase):
    def test_fonts_ofl_and_plex_rfn_compliance(self) -> None:
        fonts_md = (ROOT / "assets" / "FONTS.md").read_text(encoding="utf-8")
        for needle in (
            'with Reserved Font Name "Plex"',
            "Copyright 2022 The Instrument Serif Project Authors",
            "Copyright 2022 The Inter Project Authors",
            "@ibm/plex-mono@2.5.0",
            "SIL OPEN FONT LICENSE Version 1.1",
        ):
            self.assertTrue(needle in fonts_md, f"missing expected notice {needle!r} in assets/FONTS.md")
        self.assertTrue("unmodified" in fonts_md.lower(), "missing unmodified Original Version note in assets/FONTS.md")
        self.assertGreater(len(fonts_md), 4000)
        # Ensure no 4-part dotted version strings trigger IPv4 regex scanners.
        self.assertIsNone(re.search(r"\b\d+\.\d+\.\d+\.\d+\b", fonts_md))

        blobs_by_svg: list[list[tuple[str, str, str, bytes]]] = []
        for path in SVG_PATHS:
            raw = path.read_text(encoding="utf-8")
            entries = extract_woff2_entries(raw)
            self.assertEqual(len(entries), 7, f"expected 7 embedded WOFF2 fonts in {path.name}")
            for fam, weight, _style, data in entries:
                self.assertTrue(data.startswith(b"wOF2"), f"non-WOFF2 blob for {fam} {weight}")

            plex_entries = {(weight, style): data for fam, weight, style, data in entries if fam == "IBM Plex Mono"}
            self.assertEqual(set(plex_entries.keys()), {("400", "normal"), ("500", "normal")})

            reg = plex_entries[("400", "normal")]
            med = plex_entries[("500", "normal")]
            self.assertEqual(len(reg), IBM_PLEX_MONO_400_BYTES)
            self.assertEqual(hashlib.sha256(reg).hexdigest(), IBM_PLEX_MONO_400_SHA256)
            self.assertEqual(len(med), IBM_PLEX_MONO_500_BYTES)
            self.assertEqual(hashlib.sha256(med).hexdigest(), IBM_PLEX_MONO_500_SHA256)

            root = ET.fromstring(raw)
            meta = root.find("{http://www.w3.org/2000/svg}metadata")
            self.assertIsNotNone(meta, f"missing <metadata> license block in {path.name}")
            meta_text = "".join(meta.itertext())
            for needle in (
                'with Reserved Font Name "Plex"',
                "Copyright 2022 The Instrument Serif Project Authors",
                "Copyright 2022 The Inter Project Authors",
                "SIL OPEN FONT LICENSE Version 1.1",
            ):
                self.assertTrue(needle in meta_text, f"missing {needle!r} in <metadata> of {path.name}")
            self.assertGreater(len(meta_text), 3500)

            blobs_by_svg.append(entries)

        self.assertEqual(blobs_by_svg[0], blobs_by_svg[1], "light and dark SVG WOFF2 payloads differ")


if __name__ == "__main__":
    unittest.main()
