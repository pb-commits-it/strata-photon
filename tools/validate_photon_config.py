#!/usr/bin/env python3
"""Static schema, cross-field, and grounded hardware-fit validator for Strata Photon launch profiles.

Uses Python 3.10+ standard library only (zero external `jsonschema` dependency).
Every RAM and VRAM estimate term is grounded in the repository's own engine and fit constants
and labeled explicitly as an estimate (with the host RAM advisory labeled as a conservative
estimate).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH = ROOT / "configs" / "launch-profile.schema.json"
SETTINGS_REGISTER_PATH = ROOT / "data" / "settings-register.json"
GENERATE_CPP_PATH = ROOT / "src" / "program" / "generate.cpp"

# Supported fused AVX-512 i-quant type IDs (src/kernels/cpu/iq_avx512.cpp:1308 `iq512f_supported`).
FUSED_IQ512_TYPES = frozenset({16, 17, 18, 21, 22})

# Grounded RAM model constants:
SYSTEM_HEADROOM_GIB = 10.0           # setup.py:6405 LOW_RAM_HEADROOM_GB, apps/host/src/lib/native-fit.ts:22 SYSTEM_ROOM_GB
STAGING_FLOOR_GIB = 2.0              # src/program/generate.cpp:11495-11496 checkpoints and prompt staging
DEFAULT_PROMPT_CACHE_SLOTS = 6       # src/program/generate.cpp:1251
CHECKPOINT_SLOT_MIB = 118.0          # src/program/generate.cpp:1251 (~118 MB per checkpoint slot)
CONV_CACHE_PARKING_FLOOR_MIB = 2560  # src/program/generate.cpp:1255-1256
CONV_CACHE_MAX_MIB = 8192            # include/strata/core/conversation_memory.hpp:117
CONV_CACHE_MIN_MIB = 1024            # include/strata/core/conversation_memory.hpp:119
CONV_CACHE_STEP_MIB = 256            # include/strata/core/conversation_memory.hpp:118

# Grounded VRAM model constants (strata_control/vram_fit.py, strata_control/drafting.py, apps/host/src/lib/native-fit.ts):
MIN_CARD_GIB = 5.0                   # strata_control/vram_fit.py:55 MIN_CARD_GB
GAP_OTHER_MIB = 250                  # strata_control/vram_fit.py:54 GAP_OTHER_MIB
GAP_INTEL_MIB = 471                  # strata_control/vram_fit.py:53 GAP_MIB["intel"]
SESSION_FIXED_MIB = 121.0            # strata_control/vram_fit.py:48
KV_LAYERS = 13                       # apps/host/src/lib/native-fit.ts:42
KV_BYTES = {"fp16": 2112, "int8": 1056, "q4_0": 576, "k8v4": 816}   # strata_control/vram_fit.py:49
KV_MEASURED_FACTOR = 1.054           # strata_control/vram_fit.py:50
KV_RESIDENT_MIN = 4096               # strata_control/vram_fit.py:94
STREAM_EXTRA_BYTES = 1400            # strata_control/vram_fit.py:96
DRAFTER_MIB = {"mtp": 1082, "dflash2": 890, "auto": 1082, "off": 0}  # strata_control/drafting.py:51
DEFAULT_RESERVE_MIB = 700            # src/program/generate.cpp:939
LATE_ALLOC_MIB = 256                 # include/strata/core/auto_cache.hpp:23 kLateAllocMib
BASE_GENERIC_MIB = 2448              # strata_control/vram_fit.py:58
WORKING_CACHE_MIB = 263 * 2.54       # strata_control/vram_fit.py:79 (668.02 MiB)
VRAM_CACHE_WARN_GIB = 2.0

# Flash-Next dense weights excluding 32K int8 KV cache:
# 5.0 - cacheGb(32768, "int8") = 5.0 - (121 + 32768*13*1056*1.054 / 2^20) / 1024 = 4.4403 GiB (~4.44 GiB).
FLASH_NEXT_DENSE_GIB = 5.0 - (
    (SESSION_FIXED_MIB + 32768 * KV_LAYERS * KV_BYTES["int8"] * KV_MEASURED_FACTOR / (2**20)) / 1024.0
)

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
HOME_PATH_RE = re.compile(r"(^/home/|^/Users/|^[A-Za-z]:\\Users\\)")


# ------------------------------------------------------------------------------
# Stdlib Draft 2020-12 JSON Schema subset validator
# ------------------------------------------------------------------------------


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_schema_node(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    errs: list[str] = []

    expected_type = schema.get("type")
    if expected_type is not None:
        ok = (
            (expected_type == "object" and isinstance(value, dict))
            or (expected_type == "array" and isinstance(value, list))
            or (expected_type == "string" and isinstance(value, str))
            or (expected_type == "integer" and _is_int(value))
            or (expected_type == "number" and _is_number(value))
            or (expected_type == "boolean" and isinstance(value, bool))
            or (expected_type == "null" and value is None)
        )
        if not ok:
            errs.append(f"{path}: expected type {expected_type!r}, got {type(value).__name__}")
            return errs

    if "const" in schema and value != schema["const"]:
        errs.append(f"{path}: expected constant {schema['const']!r}, got {value!r}")

    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: value {value!r} not in allowed enum {schema['enum']!r}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errs.append(f"{path}: string shorter than minLength {schema['minLength']}")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            errs.append(f"{path}: string {value!r} does not match pattern {schema['pattern']!r}")

    if _is_number(value):
        num = float(value)
        if "minimum" in schema and num < float(schema["minimum"]):
            errs.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "exclusiveMinimum" in schema and num <= float(schema["exclusiveMinimum"]):
            errs.append(f"{path}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "maximum" in schema and num > float(schema["maximum"]):
            errs.append(f"{path}: {value} > maximum {schema['maximum']}")
        if "exclusiveMaximum" in schema and num >= float(schema["exclusiveMaximum"]):
            errs.append(f"{path}: {value} >= exclusiveMaximum {schema['exclusiveMaximum']}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errs.append(f"{path}: array has {len(value)} items, expected at least {schema['minItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                errs.extend(validate_schema_node(item, item_schema, f"{path}[{idx}]"))

    if isinstance(value, dict):
        for req in schema.get("required", ()):
            if req not in value:
                errs.append(f"{path}: missing required property {req!r}")

        prop_names_schema = schema.get("propertyNames")
        if isinstance(prop_names_schema, dict):
            for k in value:
                errs.extend(validate_schema_node(k, prop_names_schema, f"{path}.<key:{k}>"))

        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                errs.extend(validate_schema_node(v, props[k], f"{path}.{k}"))
            elif addl is False:
                errs.append(f"{path}: unexpected property {k!r} (additionalProperties=false)")
            elif isinstance(addl, dict):
                errs.extend(validate_schema_node(v, addl, f"{path}.{k}"))

    return errs


# ------------------------------------------------------------------------------
# Codebase loaders (CLI flags & settings register)
# ------------------------------------------------------------------------------


def load_generate_cpp_flags(generate_cpp: Path = GENERATE_CPP_PATH) -> set[str]:
    src = generate_cpp.read_text(encoding="utf-8")
    start = src.index("const std::string a = argv[i];")
    end = src.index('std::fprintf(stderr, "unknown argument: %s\\n"', start)
    block = src[start:end]
    return set(re.findall(r'\ba\s*==\s*"(--[a-z0-9-]+)"', block))


def load_settings_register(register_path: Path = SETTINGS_REGISTER_PATH) -> dict[str, str]:
    raw = json.loads(register_path.read_text(encoding="utf-8"))
    return {entry["name"]: str(entry.get("status", "")) for entry in raw.get("settings", [])}


# ------------------------------------------------------------------------------
# Grounded hardware-fit helpers
# ------------------------------------------------------------------------------


def auto_conversation_cache_mib(available_mib: float, min_free_mib: int = CONV_CACHE_PARKING_FLOOR_MIB) -> int:
    """Exact mirror of include/strata/core/conversation_memory.hpp:112-120."""
    usable = int(available_mib) - min_free_mib
    if usable <= 0:
        return 0
    mib = (usable * 2) // 5
    if mib > CONV_CACHE_MAX_MIB:
        mib = CONV_CACHE_MAX_MIB
    mib -= mib % CONV_CACHE_STEP_MIB
    return mib if mib >= CONV_CACHE_MIN_MIB else 0


def kv_session_mib(ctx_len: int, kv: str = "int8", kv_resident: int = 0) -> float:
    """Mirror of strata_control/vram_fit.py:122-129."""
    bpt = KV_BYTES.get(kv.lower(), KV_BYTES["int8"])
    if kv_resident and 0 < kv_resident < ctx_len:
        cells = max(int(kv_resident), KV_RESIDENT_MIN)
        if cells < ctx_len:
            return (
                SESSION_FIXED_MIB
                + cells * KV_LAYERS * bpt * KV_MEASURED_FACTOR / (2**20)
                + ctx_len * STREAM_EXTRA_BYTES / (2**20)
            )
    return SESSION_FIXED_MIB + ctx_len * KV_LAYERS * bpt * KV_MEASURED_FACTOR / (2**20)


def _extract_cli_value(cli: list[str], flag: str) -> str | None:
    if flag not in cli:
        return None
    idx = cli.index(flag)
    if idx + 1 >= len(cli):
        return None
    return cli[idx + 1]


def _infer_backend(hw: dict[str, Any]) -> str:
    explicit = hw.get("backend")
    if isinstance(explicit, str) and explicit:
        return explicit.lower()
    gpu_low = str(hw.get("gpu", "")).lower()
    if "apple" in gpu_low or "metal" in gpu_low:
        return "metal"
    if "intel" in gpu_low or "arc" in gpu_low or "sycl" in gpu_low:
        return "sycl"
    if "radeon" in gpu_low or "rocm" in gpu_low or "rx " in gpu_low or "gfx" in gpu_low:
        return "hip"
    return "cuda"


def _infer_vram_gib(hw: dict[str, Any], cli_override: float | None = None) -> float | None:
    if cli_override is not None:
        return float(cli_override)
    if _is_number(hw.get("vram_gib")):
        return float(hw["vram_gib"])
    m = re.search(r"(\d+(?:\.\d+)?)\s*Gi?B\b", str(hw.get("gpu", "")), re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def validate_profile(
    profile: dict[str, Any],
    *,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    example_mode: bool = False,
    vram_gib_override: float | None = None,
    drafter_vram_mib_override: float | None = None,
    dense_vram_gib_override: float | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema_errs = validate_schema_node(profile, schema, "$")
    errors.extend(schema_errs)
    if schema_errs:
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "hardware_fit": None,
        }

    model = profile["model"]
    hw = profile["hardware_profile"]
    cli: list[str] = list(profile["engine_cli_example"])
    mtp_cli: list[str] = list(profile.get("engine_cli_mtp_optional", []))
    server = profile["server"]
    env = profile["environment"]
    tg = profile["thermal_guard"]

    # 1. Engine CLI flag checks against src/program/generate.cpp.
    valid_flags = load_generate_cpp_flags()
    for list_name, tokens in (("engine_cli_example", cli), ("engine_cli_mtp_optional", mtp_cli)):
        for tok in tokens:
            if tok.startswith("--") and tok not in valid_flags:
                errors.append(f"{list_name}: unknown strata CLI flag {tok!r} (not accepted by src/program/generate.cpp)")

    backend = _infer_backend(hw)
    has_serve = "--serve" in cli

    # Distinct per-flag reasons for non-Metal --serve profiles (F4).
    if has_serve and backend != "metal":
        if "--spec" not in cli:
            errors.append(
                "engine_cli_example: --serve on non-Metal requires --spec >= 2 "
                "(engine refuses startup with exit code 2 at src/program/generate.cpp:11439-11443)"
            )
        else:
            raw_spec = _extract_cli_value(cli, "--spec")
            try:
                spec_val = int(raw_spec) if raw_spec is not None else -1
            except ValueError:
                spec_val = -1
            if spec_val < 2:
                errors.append(
                    f"engine_cli_example: --serve on non-Metal requires --spec >= 2 (got {raw_spec!r}; "
                    "engine refuses startup with exit code 2 at src/program/generate.cpp:11439-11443)"
                )

        if "--prefill" not in cli or _extract_cli_value(cli, "--prefill") is None:
            errors.append(
                "engine_cli_example: --serve on non-Metal requires --prefill <auto|N> "
                "(engine refuses startup with exit code 2 when prefill_chunk <= 0 at src/program/generate.cpp:11439-11443)"
            )

        if "--native" not in cli or _extract_cli_value(cli, "--native") is None:
            errors.append(
                "engine_cli_example: --serve with --prefill requires --native <gguf_path> "
                "(--prefill requires --native at src/program/generate.cpp:1329)"
            )

        if "--max-context" not in cli or _extract_cli_value(cli, "--max-context") is None:
            errors.append(
                f"engine_cli_example: --serve omits --max-context "
                f"(engine falls back to 4096 tokens at src/program/generate.cpp:740, disagreeing with server.ctx_len={server['ctx_len']})"
            )
    else:
        if "--spec" in cli:
            raw_spec = _extract_cli_value(cli, "--spec")
            try:
                spec_val = int(raw_spec) if raw_spec is not None else 0
            except ValueError:
                errors.append(f"engine_cli_example: invalid --spec integer {raw_spec!r}")
            else:
                if spec_val < 2:
                    warnings.append(
                        f"engine_cli_example: --spec {spec_val} < 2 disables speculative drafting outside --serve"
                    )

    if "--spec-min-p" in cli:
        raw_mp = _extract_cli_value(cli, "--spec-min-p")
        try:
            mp = float(raw_mp) if raw_mp is not None else -1.0
        except ValueError:
            errors.append(f"engine_cli_example: invalid --spec-min-p float {raw_mp!r}")
        else:
            if not (0.0 <= mp <= 1.0):
                errors.append(f"engine_cli_example: --spec-min-p must be within [0.0, 1.0], got {mp}")

    if "--max-context" in cli:
        raw_ctx = _extract_cli_value(cli, "--max-context")
        try:
            cli_ctx = int(raw_ctx) if raw_ctx is not None else -1
        except ValueError:
            errors.append(f"engine_cli_example: invalid --max-context integer {raw_ctx!r}")
        else:
            if cli_ctx != int(server["ctx_len"]):
                errors.append(
                    f"engine_cli_example: --max-context {cli_ctx} does not match server.ctx_len {server['ctx_len']}"
                )

    # 2. Settings register & environment cross-checks.
    reg = load_settings_register()
    for k in env:
        if k not in reg:
            errors.append(f"environment: {k!r} is not registered in data/settings-register.json")
        elif reg[k] == "retired":
            errors.append(f"environment: {k!r} has status 'retired' in data/settings-register.json")

    if "STRATA_ARENA_MAX_NVME_C" in env:
        try:
            env_cap = float(env["STRATA_ARENA_MAX_NVME_C"])
            if abs(env_cap - float(tg["arena_load_cap_c"])) > 1e-6:
                errors.append(
                    f"environment.STRATA_ARENA_MAX_NVME_C ({env_cap}) != thermal_guard.arena_load_cap_c ({tg['arena_load_cap_c']})"
                )
        except ValueError:
            errors.append(f"environment.STRATA_ARENA_MAX_NVME_C is not a valid number: {env['STRATA_ARENA_MAX_NVME_C']!r}")

    if "STRATA_ARENA_MAX_PAUSE_SEC" in env:
        try:
            env_pause = float(env["STRATA_ARENA_MAX_PAUSE_SEC"])
            if abs(env_pause - float(tg["arena_max_pause_sec"])) > 1e-6:
                errors.append(
                    f"environment.STRATA_ARENA_MAX_PAUSE_SEC ({env_pause}) != thermal_guard.arena_max_pause_sec ({tg['arena_max_pause_sec']})"
                )
        except ValueError:
            errors.append(f"environment.STRATA_ARENA_MAX_PAUSE_SEC is not a valid number: {env['STRATA_ARENA_MAX_PAUSE_SEC']!r}")

    if "STRATA_IQ512_FUSED_MIN" in env and "STRATA_IQ512_FUSED_MAX" in env:
        try:
            fmin = int(env["STRATA_IQ512_FUSED_MIN"])
            fmax = int(env["STRATA_IQ512_FUSED_MAX"])
            if fmin > fmax:
                errors.append(f"environment: STRATA_IQ512_FUSED_MIN ({fmin}) > STRATA_IQ512_FUSED_MAX ({fmax})")
        except ValueError:
            errors.append("environment: STRATA_IQ512_FUSED_MIN / MAX must be integers")

    if "STRATA_IQ512_FUSED_TYPES" in env:
        for tok in env["STRATA_IQ512_FUSED_TYPES"].split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                tid = int(tok)
            except ValueError:
                errors.append(f"environment.STRATA_IQ512_FUSED_TYPES: invalid type ID {tok!r}")
                continue
            if tid not in FUSED_IQ512_TYPES:
                errors.append(
                    f"environment.STRATA_IQ512_FUSED_TYPES: unsupported type ID {tid} "
                    f"(allowed: {sorted(FUSED_IQ512_TYPES)} per iq512f_supported)"
                )

    # 3. Thermal guard monotonicity.
    arena_cap = float(tg["arena_load_cap_c"])
    arena_hys = float(tg["arena_hysteresis_c"])
    soft_pace = float(tg["runtime_soft_pace_c"])
    hard_stop = float(tg["runtime_hard_stop_c"])
    if arena_cap > 0.0:
        if not (arena_hys < arena_cap):
            errors.append(f"thermal_guard: arena_hysteresis_c ({arena_hys}) must be < arena_load_cap_c ({arena_cap})")
        if not (arena_cap <= soft_pace < hard_stop):
            errors.append(
                f"thermal_guard: require arena_load_cap_c ({arena_cap}) <= runtime_soft_pace_c ({soft_pace}) "
                f"< runtime_hard_stop_c ({hard_stop})"
            )
    else:
        if not (soft_pace < hard_stop):
            errors.append(
                f"thermal_guard: require runtime_soft_pace_c ({soft_pace}) < runtime_hard_stop_c ({hard_stop})"
            )

    # 4. Path neutrality (--example-mode) and bind_host policy.
    if example_mode:
        path_fields: list[tuple[str, str]] = [
            ("model.gguf_path", str(model["gguf_path"])),
            ("model.pack_dir", str(model["pack_dir"])),
        ]
        for idx, tok in enumerate(cli):
            path_fields.append((f"engine_cli_example[{idx}]", tok))
        for idx, tok in enumerate(mtp_cli):
            path_fields.append((f"engine_cli_mtp_optional[{idx}]", tok))
        for fname, fval in path_fields:
            if HOME_PATH_RE.search(fval):
                errors.append(f"{fname}: user-home path {fval!r} is disallowed in --example-mode")

    bind_host = str(server["bind_host"]).strip()
    if bind_host not in LOOPBACK_HOSTS:
        warnings.append(
            f"server.bind_host={bind_host!r} exposes the server beyond loopback (127.0.0.1); "
            "per AGENTS.md an API key is strongly recommended outside localhost."
        )

    # 5. Grounded static hardware-fit estimate (Host RAM & GPU VRAM; labeled as estimates, never exact).
    ram_gib = float(hw["ram_gib"])
    arena_gib = float(model["expert_arena_gib"])
    min_free_mib = int(tg["min_mem_available_mib"])
    min_free_gib = min_free_mib / 1024.0

    raw_pc = _extract_cli_value(cli, "--prompt-cache")
    prompt_cache_slots = int(raw_pc) if (raw_pc and raw_pc.isdigit()) else DEFAULT_PROMPT_CACHE_SLOTS
    checkpoints_and_staging_gib = max(STAGING_FLOOR_GIB, prompt_cache_slots * CHECKPOINT_SLOT_MIB / 1024.0)

    raw_conv_mib = _extract_cli_value(cli, "--conversation-cache-mib")
    explicit_conv_gib = 0.0
    if raw_conv_mib is not None and raw_conv_mib.isdigit():
        explicit_conv_gib = int(raw_conv_mib) / 1024.0
        conv_cache_gib = explicit_conv_gib
        conv_cache_source = "explicit_flag"
    else:
        post_load_avail_mib = max(0.0, (ram_gib - arena_gib - checkpoints_and_staging_gib) * 1024.0)
        conv_cache_gib = auto_conversation_cache_mib(post_load_avail_mib, CONV_CACHE_PARKING_FLOOR_MIB) / 1024.0
        conv_cache_source = "auto_conversation_cache_mib_estimate"

    estimated_ram_budget_gib = (
        arena_gib + SYSTEM_HEADROOM_GIB + checkpoints_and_staging_gib + conv_cache_gib + min_free_gib
    )

    if arena_gib + min_free_gib >= ram_gib:
        errors.append(
            f"Host RAM error: expert_arena_gib ({arena_gib:.2f}) + min_mem_available ({min_free_gib:.2f} GiB) "
            f"= {arena_gib + min_free_gib:.2f} GiB >= ram_gib ({ram_gib:.2f} GiB)"
        )
    elif arena_gib + checkpoints_and_staging_gib + explicit_conv_gib + min_free_gib > ram_gib:
        errors.append(
            f"Host RAM error: arena ({arena_gib:.2f}) + staging ({checkpoints_and_staging_gib:.2f}) "
            f"+ explicit_conv_cache ({explicit_conv_gib:.2f}) + min_mem_available ({min_free_gib:.2f}) "
            f"> ram_gib ({ram_gib:.2f} GiB)"
        )
    elif estimated_ram_budget_gib > ram_gib:
        # F3: Explicitly labeled as a conservative estimate.
        warnings.append(
            f"Host RAM conservative estimate warning: estimated_ram_budget_gib={estimated_ram_budget_gib:.2f} GiB "
            f"(arena {arena_gib:.2f} + system headroom {SYSTEM_HEADROOM_GIB:.1f} + staging {checkpoints_and_staging_gib:.2f} "
            f"+ conversation cache {conv_cache_gib:.2f} + {min_free_mib} MiB low-memory guard) exceeds ram_gib "
            f"({ram_gib:.2f} GiB). Note: this is a conservative estimate (the 10 GiB headroom overlaps part of engine "
            "staging and conversation-cache auto-sizing starts from post-load available RAM), consistent with tight "
            "64 GB operation."
        )

    # GPU VRAM estimate.
    vram_gib = _infer_vram_gib(hw, vram_gib_override)
    ctx_len = int(server["ctx_len"])
    kv_fmt = (_extract_cli_value(cli, "--kv") or "int8").lower()
    raw_kvr = _extract_cli_value(cli, "--kv-resident")
    kv_resident = int(raw_kvr) if (raw_kvr and raw_kvr.isdigit()) else 0
    raw_res = _extract_cli_value(cli, "--vram-reserve-mib")
    reserve_mib = int(raw_res) if (raw_res and raw_res.isdigit()) else DEFAULT_RESERVE_MIB

    driver_gap_mib = GAP_INTEL_MIB if backend == "sycl" else GAP_OTHER_MIB
    kv_mib = kv_session_mib(ctx_len, kv_fmt, kv_resident)
    draft_mode = str(server["draft_mode"])
    drafter_mib = (
        float(drafter_vram_mib_override)
        if drafter_vram_mib_override is not None
        else float(DRAFTER_MIB.get(draft_mode, DRAFTER_MIB["auto"]))
    )
    dense_gib = float(dense_vram_gib_override) if dense_vram_gib_override is not None else FLASH_NEXT_DENSE_GIB

    hard_floor_gib = (
        driver_gap_mib + BASE_GENERIC_MIB + kv_mib + drafter_mib + reserve_mib + LATE_ALLOC_MIB
    ) / 1024.0
    estimated_vram_budget_gib = (
        (driver_gap_mib + kv_mib + drafter_mib + reserve_mib + LATE_ALLOC_MIB) / 1024.0 + dense_gib
    )
    expert_cache_room_gib: float | None = None

    if vram_gib is not None:
        expert_cache_room_gib = vram_gib - estimated_vram_budget_gib
        if vram_gib < MIN_CARD_GIB:
            errors.append(
                f"GPU VRAM error: vram_gib ({vram_gib:.2f} GiB) < MIN_CARD_GB ({MIN_CARD_GIB:.1f} GiB, strata_control/vram_fit.py:55)"
            )
        elif hard_floor_gib > vram_gib:
            errors.append(
                f"GPU VRAM error: estimated hard floor ({hard_floor_gib:.2f} GiB) exceeds vram_gib ({vram_gib:.2f} GiB)"
            )
        elif expert_cache_room_gib < VRAM_CACHE_WARN_GIB or (expert_cache_room_gib * 1024.0) < WORKING_CACHE_MIB:
            warnings.append(
                f"GPU VRAM estimate warning: remaining expert-cache room ({expert_cache_room_gib:.2f} GiB) "
                f"is below {VRAM_CACHE_WARN_GIB:.1f} GiB (or {WORKING_CACHE_MIB:.0f} MiB working cache)"
            )

    hardware_fit: dict[str, Any] = {
        "note": "Static hardware-fit estimates grounded in repository constants — not exact runtime allocations.",
        "backend_inferred": backend,
        "ram": {
            "ram_gib": ram_gib,
            "arena_gib": arena_gib,
            "system_headroom_gib": SYSTEM_HEADROOM_GIB,
            "checkpoints_and_staging_gib": round(checkpoints_and_staging_gib, 3),
            "conversation_cache_gib": round(conv_cache_gib, 3),
            "conversation_cache_max_gib": round(CONV_CACHE_MAX_MIB / 1024.0, 3),
            "conversation_cache_source": conv_cache_source,
            "min_free_gib": round(min_free_gib, 3),
            "estimated_ram_budget_gib": round(estimated_ram_budget_gib, 3),
            "estimate_kind": "conservative_estimate",
        },
        "vram": {
            "vram_gib": vram_gib,
            "driver_gap_mib": driver_gap_mib,
            "kv_format": kv_fmt,
            "kv_resident": kv_resident,
            "kv_session_mib": round(kv_mib, 2),
            "drafter_mode": draft_mode,
            "drafter_mib": round(drafter_mib, 1),
            "optional_mtp_cli_present": "--mtp" in mtp_cli,
            "reserve_mib": reserve_mib,
            "late_alloc_mib": LATE_ALLOC_MIB,
            "hard_floor_base_mib": BASE_GENERIC_MIB,
            "hard_floor_gib": round(hard_floor_gib, 3),
            "flash_next_dense_gib": round(dense_gib, 3),
            "estimated_vram_budget_gib": round(estimated_vram_budget_gib, 3),
            "estimated_expert_cache_room_gib": round(expert_cache_room_gib, 3)
            if expert_cache_room_gib is not None
            else None,
            "estimate_kind": "grounded_estimate",
        },
    }

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "hardware_fit": hardware_fit,
    }


def _format_text(rep: dict[str, Any], path: Path) -> str:
    status = "VALID" if rep["valid"] else "INVALID"
    lines = [
        f"Config validation ({path.name}): {status} (errors={len(rep['errors'])}, warnings={len(rep['warnings'])})"
    ]
    hf = rep.get("hardware_fit")
    if hf:
        ram = hf["ram"]
        vram = hf["vram"]
        lines.append(
            f"  Host RAM (conservative estimate): {ram['estimated_ram_budget_gib']:.2f} GiB budget vs {ram['ram_gib']:.2f} GiB RAM "
            f"(arena={ram['arena_gib']:.2f}, headroom={ram['system_headroom_gib']:.1f}, staging={ram['checkpoints_and_staging_gib']:.2f}, "
            f"conv_cache={ram['conversation_cache_gib']:.2f}, guard={ram['min_free_gib']:.2f})"
        )
        lines.append(
            f"  GPU VRAM (estimate, backend={hf['backend_inferred']}): vram={vram['vram_gib']} GiB, "
            f"hard_floor={vram['hard_floor_gib']:.2f} GiB, dense={vram['flash_next_dense_gib']:.2f} GiB, "
            f"kv={vram['kv_session_mib']:.1f} MiB, drafter={vram['drafter_mib']:.0f} MiB, "
            f"est_cache_room={vram['estimated_expert_cache_room_gib']} GiB"
        )
    for e in rep["errors"]:
        lines.append(f"  ERROR: {e}")
    for w in rep["warnings"]:
        lines.append(f"  WARN:  {w}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Validate Strata Photon launch profiles against JSON Schema Draft 2020-12 and grounded hardware-fit estimates."
    )
    ap.add_argument("config", type=Path, help="Path to launch-profile JSON file")
    ap.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA_PATH, help="JSON Schema path")
    ap.add_argument("--example-mode", action="store_true", help="Disallow absolute user-home paths (/home/, /Users/, C:\\Users\\)")
    ap.add_argument("--strict", action="store_true", help="Exit 1 on warnings as well as errors")
    ap.add_argument("--vram-gib", type=float, default=None, help="Override GPU VRAM size in GiB")
    ap.add_argument("--drafter-vram-mib", type=float, default=None, help="Override drafter VRAM budget in MiB")
    ap.add_argument("--dense-vram-gib", type=float, default=None, help="Override dense non-KV VRAM estimate in GiB (default ~4.44)")
    ap.add_argument("--format", choices=("text", "json"), default="text", help="Output format (default: text)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if not args.config.is_file():
        print(f"error: config file not found: {args.config}", file=sys.stderr)
        return 2
    try:
        profile = json.loads(args.config.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"error: invalid JSON in {args.config}: {exc}", file=sys.stderr)
        return 1

    rep = validate_profile(
        profile,
        schema_path=args.schema,
        example_mode=args.example_mode,
        vram_gib_override=args.vram_gib,
        drafter_vram_mib_override=args.drafter_vram_mib,
        dense_vram_gib_override=args.dense_vram_gib,
    )
    if args.format == "json":
        print(json.dumps(rep, indent=2))
    else:
        print(_format_text(rep, args.config))

    if rep["errors"]:
        return 1
    if args.strict and rep["warnings"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
