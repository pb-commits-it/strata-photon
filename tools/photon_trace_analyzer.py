#!/usr/bin/env python3
"""Offline prompt-cache prefix-hit and prefill-chunking trace analyzer for Strata Photon.

Parses strictly numeric telemetry fields across four Strata log formats:
  - Format A: engine stderr (`src/program/generate.cpp:21338-21343`, `serve/server.py:536-540`)
  - Format B: server request echo (`serve/server.py:744-746`; `cancelled=None` unknown)
  - Format C: engine stdout protocol (`RESUME`, `PP`, `DONE ... chunk=... experts_streamed=...`)
  - Format D: structured numeric JSONL

Computes nearest-rank throughput quantiles aligned with `benchmarks/RESULTS.md`, prefix-hit
metrics, pure chunking arithmetic from `include/strata/prefill/equal_cut_rule.hpp`
(`chunk_model_scope = pure_equal_cut_rule_arithmetic_only`), and checkpoint retention replay
matching `include/strata/program/conv_cache.hpp`.

Python 3.10+ standard library only.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# Pure constants matching include/strata/prefill/equal_cut_rule.hpp:67-69.
K_EQUAL_MIN_CHUNK = 6144
K_EQUAL_MIN_CHUNK2 = 5400
K_EQUAL_MIN_APPLIES = 8192

# Cited CLI defaults from src/program/generate.cpp and src/prefill/prefill.cpp.
DEFAULT_MAX_CHUNK = 8192        # src/program/generate.cpp:957
DEFAULT_STREAM_FLOOR = 1024     # src/prefill/prefill.cpp:368 (kStreamAllMinDefault; live value varies by card/env)
DEFAULT_SHORT_READ = 64         # src/program/generate.cpp:1291
DEFAULT_CACHE_SLOTS = 6         # src/program/generate.cpp:1251
CHUNK_MODEL_SCOPE = "pure_equal_cut_rule_arithmetic_only"

# Format A: engine stderr (src/program/generate.cpp:21338-21343).
_FMT_A_RE = re.compile(
    r"prompt\s+(?P<prompt>\d+)\s+tokens\s*=\s*(?P<reused>\d+)\s+reused\s*\+\s*"
    r"(?P<read>\d+)(?:\s+of\s+(?P<fresh>\d+))?\s+read\s+in\s+(?P<read_ms>[\d.]+)\s+ms\s*"
    r"\((?P<pp>[\d.]+)\s+tok/s\),\s*"
    r"(?P<gen>\d+)\s+generated\s+in\s+(?P<decode_ms>[\d.]+)\s+ms\s*"
    r"\((?P<tg>[\d.]+)\s+tok/s\)"
    r"(?:,\s*drafts\s+accepted\s+(?P<acc>\d+)\s+of\s+(?P<off>\d+)"
    r"(?:,\s*(?P<ckpt>\d+)\s+checkpoints)?)?"
    r"(?P<cancelled>\s*\(cancelled\))?"
)

# Format B: server echoed request line (serve/server.py:744-746).
_FMT_B_RE = re.compile(
    r"\[strata\]\s+request\s+prompt\s+(?P<prompt>\d+)\s+cached\s+(?P<reused>\d+)\s+"
    r"output\s+(?P<gen>\d+)\s+prompt_read\s+(?P<read_ms>[\d.]+)\s+ms\s+"
    r"total\s+(?P<total_ms>[\d.]+)\s+ms\s+prefill\s+(?P<pp>[\d.]+)\s+tok/s\s+"
    r"decode\s+(?P<tg>[\d.]+)\s+tok/s"
)

# Format C: engine stdout protocol lines (src/program/generate.cpp:10373,18059,21191).
_FMT_C_RESUME_RE = re.compile(r"^RESUME\s+(?P<reused>\d+)\s*$")
_FMT_C_PP_RE = re.compile(
    r"^PP\s+(?P<pos>\d+)\s+(?P<total>\d+)\s+(?P<ms>[\d.]+)\s+(?P<tok_s>[\d.]+)\s*$"
)
_FMT_C_DONE_RE = re.compile(r"^DONE\s+(?P<body>.+)$")


@dataclass
class TraceRecord:
    prompt_tokens: int
    reused_tokens: int
    read_tokens: int
    read_ms: float
    prefill_tok_s: float
    gen_tokens: int
    decode_ms: float
    decode_tok_s: float
    draft_accepted: int | None = None
    draft_offered: int | None = None
    checkpoints: int | None = None
    fresh_tokens: int | None = None
    cancelled: bool | None = False
    chunk_tokens: int | None = None
    experts_streamed: int | None = None
    pp_chunks: list[tuple[int, int, float, float]] = field(default_factory=list)
    is_tail: bool = False
    pin_tokens: int | None = None
    edit_back_tokens: int | None = None
    source_format: str = "D"


_MAX_NUM_CHARS = 100
_ASCII_INT_RE = re.compile(r"^[+-]?[0-9]+$")


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if math.isfinite(val) else None
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > _MAX_NUM_CHARS or _ASCII_INT_RE.match(s) is None:
            return None
        try:
            return int(s)
        except (ValueError, OverflowError):
            return None
    return None


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > _MAX_NUM_CHARS:
            return None
        try:
            f = float(s)
        except (ValueError, OverflowError):
            return None
        return f if math.isfinite(f) else None
    return None


def _parse_done_line(
    body: str,
    pending_resume: int | None,
    pending_pp: list[tuple[int, int, float, float]],
) -> TraceRecord | None:
    tokens = body.split()
    kv: dict[str, str] = {}
    pos: list[str] = []
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
        else:
            pos.append(tok)
    if len(pos) < 8:
        return None
    gen_tokens = _safe_int(pos[0])
    prompt_tokens = _safe_int(pos[1])
    read_ms = _safe_float(pos[2])
    decode_ms = _safe_float(pos[3])
    finish = pos[4]
    draft_acc = _safe_int(pos[5])
    draft_off = _safe_int(pos[6])
    reused_tokens = _safe_int(pos[7])
    if (
        gen_tokens is None
        or prompt_tokens is None
        or read_ms is None
        or decode_ms is None
        or draft_acc is None
        or draft_off is None
        or reused_tokens is None
    ):
        return None
    if pending_resume is not None and reused_tokens == 0 and pending_resume > 0:
        reused_tokens = pending_resume
    # generate.cpp:21191 puts read_n at positional index 13 when all standard fields are present.
    if len(pos) >= 14:
        parsed_read = _safe_int(pos[13])
        read_tokens = parsed_read if parsed_read is not None else max(0, prompt_tokens - reused_tokens)
    else:
        read_tokens = max(0, prompt_tokens - reused_tokens)
    prefill_tok_s = (1000.0 * read_tokens / read_ms) if read_ms > 0.0 else 0.0
    decode_tok_s = (1000.0 * gen_tokens / decode_ms) if decode_ms > 0.0 else 0.0

    chunk_tok: int | None = None
    if "chunk" in kv:
        chunk_tok = _safe_int(kv["chunk"])
        if chunk_tok is None:
            return None

    exp_streamed: int | None = None
    if "experts_streamed" in kv:
        exp_streamed = _safe_int(kv["experts_streamed"])
        if exp_streamed is None:
            return None

    return TraceRecord(
        prompt_tokens=prompt_tokens,
        reused_tokens=reused_tokens,
        read_tokens=read_tokens,
        read_ms=read_ms,
        prefill_tok_s=prefill_tok_s,
        gen_tokens=gen_tokens,
        decode_ms=decode_ms,
        decode_tok_s=decode_tok_s,
        draft_accepted=draft_acc,
        draft_offered=draft_off,
        fresh_tokens=max(0, prompt_tokens - reused_tokens),
        cancelled=(finish == "cancel"),
        chunk_tokens=chunk_tok,
        experts_streamed=exp_streamed,
        pp_chunks=list(pending_pp),
        source_format="C",
    )


def _parse_json_line(line: str) -> TraceRecord | None:
    try:
        obj = json.loads(line)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(obj, dict):
        return None
    if "prompt_tokens" not in obj or "reused_tokens" not in obj:
        return None
    prompt_tokens = _safe_int(obj.get("prompt_tokens"))
    reused_tokens = _safe_int(obj.get("reused_tokens"))
    if prompt_tokens is None or reused_tokens is None:
        return None

    if obj.get("read_tokens") is not None:
        read_tokens = _safe_int(obj.get("read_tokens"))
        if read_tokens is None:
            return None
    else:
        read_tokens = max(0, prompt_tokens - reused_tokens)

    read_ms = _safe_float(obj.get("read_ms", 0.0))
    gen_tokens = _safe_int(obj.get("gen_tokens", 0))
    decode_ms = _safe_float(obj.get("decode_ms", 0.0))
    if read_ms is None or gen_tokens is None or decode_ms is None:
        return None

    if obj.get("prefill_tok_s") is not None:
        prefill_tok_s = _safe_float(obj.get("prefill_tok_s"))
        if prefill_tok_s is None:
            return None
    else:
        prefill_tok_s = (1000.0 * read_tokens / read_ms) if read_ms > 0.0 else 0.0

    if obj.get("decode_tok_s") is not None:
        decode_tok_s = _safe_float(obj.get("decode_tok_s"))
        if decode_tok_s is None:
            return None
    else:
        decode_tok_s = (1000.0 * gen_tokens / decode_ms) if decode_ms > 0.0 else 0.0

    raw_cancel = obj.get("cancelled", False)
    cancelled: bool | None = raw_cancel if (raw_cancel is None or isinstance(raw_cancel, bool)) else bool(raw_cancel)

    draft_acc: int | None = None
    if obj.get("draft_accepted") is not None:
        draft_acc = _safe_int(obj.get("draft_accepted"))
        if draft_acc is None:
            return None
    draft_off: int | None = None
    if obj.get("draft_offered") is not None:
        draft_off = _safe_int(obj.get("draft_offered"))
        if draft_off is None:
            return None
    is_tail = bool(obj.get("is_tail", False))
    pin_tokens: int | None = None
    if obj.get("pin_tokens") is not None:
        pin_tokens = _safe_int(obj.get("pin_tokens"))
        if pin_tokens is None:
            return None
    edit_back: int | None = None
    if obj.get("edit_back_tokens") is not None:
        edit_back = _safe_int(obj.get("edit_back_tokens"))
        if edit_back is None:
            return None
    return TraceRecord(
        prompt_tokens=prompt_tokens,
        reused_tokens=reused_tokens,
        read_tokens=read_tokens,
        read_ms=read_ms,
        prefill_tok_s=prefill_tok_s,
        gen_tokens=gen_tokens,
        decode_ms=decode_ms,
        decode_tok_s=decode_tok_s,
        draft_accepted=draft_acc,
        draft_offered=draft_off,
        fresh_tokens=max(0, prompt_tokens - reused_tokens),
        cancelled=cancelled,
        is_tail=is_tail,
        pin_tokens=pin_tokens,
        edit_back_tokens=edit_back,
        source_format="D",
    )


def parse_trace_lines(lines: Iterable[str]) -> tuple[list[TraceRecord], int]:
    """Parse numeric Strata telemetry records from an iterable of text lines.

    Returns `(records, unmatched_lines)`. Unrelated or malformed non-empty lines are ignored and
    counted in `unmatched_lines`.
    """
    records: list[TraceRecord] = []
    unmatched = 0
    pending_resume: int | None = None
    pending_pp: list[tuple[int, int, float, float]] = []

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        # Format A
        ma = _FMT_A_RE.search(line)
        if ma:
            prompt_n = _safe_int(ma.group("prompt"))
            reused_n = _safe_int(ma.group("reused"))
            read_n = _safe_int(ma.group("read"))
            fresh_n = _safe_int(ma.group("fresh")) if ma.group("fresh") is not None else read_n
            read_ms = _safe_float(ma.group("read_ms"))
            pp = _safe_float(ma.group("pp"))
            gen_n = _safe_int(ma.group("gen"))
            decode_ms = _safe_float(ma.group("decode_ms"))
            tg = _safe_float(ma.group("tg"))
            acc_n = _safe_int(ma.group("acc")) if ma.group("acc") is not None else None
            off_n = _safe_int(ma.group("off")) if ma.group("off") is not None else None
            ckpt_n = _safe_int(ma.group("ckpt")) if ma.group("ckpt") is not None else None
            opt_ok = (
                (ma.group("fresh") is None or fresh_n is not None)
                and (ma.group("acc") is None or acc_n is not None)
                and (ma.group("off") is None or off_n is not None)
                and (ma.group("ckpt") is None or ckpt_n is not None)
            )
            if (
                opt_ok
                and prompt_n is not None
                and reused_n is not None
                and read_n is not None
                and read_ms is not None
                and pp is not None
                and gen_n is not None
                and decode_ms is not None
                and tg is not None
            ):
                records.append(
                    TraceRecord(
                        prompt_tokens=prompt_n,
                        reused_tokens=reused_n,
                        read_tokens=read_n,
                        read_ms=read_ms,
                        prefill_tok_s=pp,
                        gen_tokens=gen_n,
                        decode_ms=decode_ms,
                        decode_tok_s=tg,
                        draft_accepted=acc_n,
                        draft_offered=off_n,
                        checkpoints=ckpt_n,
                        fresh_tokens=fresh_n,
                        cancelled=bool(ma.group("cancelled")),
                        source_format="A",
                    )
                )
                continue
            unmatched += 1
            continue

        # Format B
        mb = _FMT_B_RE.search(line)
        if mb:
            prompt_n = _safe_int(mb.group("prompt"))
            reused_n = _safe_int(mb.group("reused"))
            read_ms = _safe_float(mb.group("read_ms"))
            total_ms = _safe_float(mb.group("total_ms"))
            pp = _safe_float(mb.group("pp"))
            gen_n = _safe_int(mb.group("gen"))
            tg = _safe_float(mb.group("tg"))
            if (
                prompt_n is not None
                and reused_n is not None
                and read_ms is not None
                and total_ms is not None
                and pp is not None
                and gen_n is not None
                and tg is not None
            ):
                read_n = max(0, prompt_n - reused_n)
                records.append(
                    TraceRecord(
                        prompt_tokens=prompt_n,
                        reused_tokens=reused_n,
                        read_tokens=read_n,
                        read_ms=read_ms,
                        prefill_tok_s=pp,
                        gen_tokens=gen_n,
                        decode_ms=max(0.0, total_ms - read_ms),
                        decode_tok_s=tg,
                        fresh_tokens=read_n,
                        cancelled=None,
                        source_format="B",
                    )
                )
                continue
            unmatched += 1
            continue

        # Format C
        mr = _FMT_C_RESUME_RE.match(line)
        if mr:
            resumed = _safe_int(mr.group("reused"))
            if resumed is not None:
                pending_resume = resumed
                pending_pp = []
                continue
            unmatched += 1
            continue
        mp = _FMT_C_PP_RE.match(line)
        if mp:
            pos_n = _safe_int(mp.group("pos"))
            tot_n = _safe_int(mp.group("total"))
            ms_f = _safe_float(mp.group("ms"))
            tok_s_f = _safe_float(mp.group("tok_s"))
            if pos_n is not None and tot_n is not None and ms_f is not None and tok_s_f is not None:
                pending_pp.append((pos_n, tot_n, ms_f, tok_s_f))
                continue
            unmatched += 1
            continue
        md = _FMT_C_DONE_RE.match(line)
        if md:
            rec = _parse_done_line(md.group("body"), pending_resume, pending_pp)
            pending_resume = None
            pending_pp = []
            if rec is not None:
                records.append(rec)
                continue

        # Format D (JSONL)
        if line.startswith("{"):
            rec = _parse_json_line(line)
            if rec is not None:
                records.append(rec)
                continue

        unmatched += 1

    return records, unmatched


# ------------------------------------------------------------------------------
# Nearest-rank quantile statistics (aligned with benchmarks/RESULTS.md)
# ------------------------------------------------------------------------------


def nearest_rank(sorted_xs: list[float], p: float) -> float:
    n = len(sorted_xs)
    idx = min(n - 1, max(0, math.ceil(p * n) - 1))
    return sorted_xs[idx]


def summarize_quantiles(values: list[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "min": None,
            "p10": None,
            "median_lower": None,
            "median_midpoint": None,
            "p90": None,
            "p95": None,
            "max": None,
        }
    xs = sorted(values)
    lo = xs[(n - 1) // 2]
    hi = xs[n // 2]
    return {
        "n": n,
        "min": round(xs[0], 3),
        "p10": round(nearest_rank(xs, 0.10), 3),
        "median_lower": round(lo, 3),
        "median_midpoint": round((lo + hi) / 2.0, 3),
        "p90": round(nearest_rank(xs, 0.90), 3),
        "p95": round(nearest_rank(xs, 0.95), 3),
        "max": round(xs[-1], 3),
    }


# ------------------------------------------------------------------------------
# Pure chunk-arithmetic mirror of include/strata/prefill/equal_cut_rule.hpp
# ------------------------------------------------------------------------------


def equal_min_chunk(n: int) -> int:
    return K_EQUAL_MIN_CHUNK2 if n == 2 else K_EQUAL_MIN_CHUNK


def short_equal(per: int, n: int, max_chunk: int) -> bool:
    return max_chunk >= K_EQUAL_MIN_APPLIES and per < equal_min_chunk(n)


def chunk_count(tokens: int, chunk: int) -> int:
    if tokens <= 0 or chunk <= 0:
        return 0
    return tokens // chunk + (1 if (tokens % chunk) != 0 else 0)


def today_chunk(tokens: int, max_chunk: int) -> int:
    if tokens <= 0 or max_chunk <= 0:
        return 0
    rounded = ((tokens + 255) // 256) * 256
    return rounded if rounded < max_chunk else max_chunk


def opt_in_chunk(tokens: int, max_chunk: int, floor: int) -> int:
    plain = today_chunk(tokens, max_chunk)
    if tokens <= 0 or max_chunk <= 0:
        return plain
    n = chunk_count(tokens, max_chunk)
    last = tokens - (n - 1) * max_chunk
    if n <= 1 or last < floor:
        return plain
    per = tokens // n + (1 if (tokens % n) != 0 else 0)
    rounded = ((per + 255) // 256) * 256
    return rounded if rounded < max_chunk else max_chunk


def equal_chunk(tokens: int, max_chunk: int, floor: int) -> int:
    plain = today_chunk(tokens, max_chunk)
    if tokens <= max_chunk or max_chunk <= 0:
        return plain
    n = chunk_count(tokens, max_chunk)
    per = tokens // n + (1 if (tokens % n) != 0 else 0)
    last = tokens - (n - 1) * per
    if per > max_chunk or last < floor or last <= 0:
        return plain
    if short_equal(per, n, max_chunk):
        return plain
    return per


def declined_equal(tokens: int, max_chunk: int, floor: int) -> int:
    if tokens <= max_chunk or max_chunk <= 0:
        return 0
    n = chunk_count(tokens, max_chunk)
    per = tokens // n + (1 if (tokens % n) != 0 else 0)
    last = tokens - (n - 1) * per
    if per > max_chunk or last < floor or last <= 0:
        return 0
    return per if short_equal(per, n, max_chunk) else 0


def simulate_chunking(
    records: list[TraceRecord],
    *,
    max_chunk: int = DEFAULT_MAX_CHUNK,
    stream_floor: int = DEFAULT_STREAM_FLOOR,
    short_read: int = DEFAULT_SHORT_READ,
    cut: str = "compare",
) -> dict[str, Any]:
    """Evaluate pure equal_cut_rule.hpp chunk arithmetic on trace read segments."""
    modes = ("today", "equal", "opt_in") if cut == "compare" else (cut,)
    short_read_segments = 0
    batched_segments = 0
    declined_count = 0

    per_mode: dict[str, dict[str, Any]] = {
        m: {
            "total_chunks": 0,
            "sub_floor_tail_chunks": 0,
            "equal_adopted": 0,
            "chunk_sizes": [],
        }
        for m in modes
    }

    for rec in records:
        if rec.read_tokens <= short_read:
            short_read_segments += 1
            continue
        seg = max(0, rec.read_tokens - 1)  # equal_cut_rule.hpp:27
        if seg <= 0:
            short_read_segments += 1
            continue
        batched_segments += 1
        if declined_equal(seg, max_chunk, stream_floor) > 0:
            declined_count += 1
        for m in modes:
            if m == "today":
                ch = today_chunk(seg, max_chunk)
            elif m == "opt_in":
                ch = opt_in_chunk(seg, max_chunk, stream_floor)
            else:
                ch = equal_chunk(seg, max_chunk, stream_floor)
            n_chunks = chunk_count(seg, ch)
            last_chunk = seg - (n_chunks - 1) * ch if n_chunks > 0 else 0
            st = per_mode[m]
            st["total_chunks"] += n_chunks
            if n_chunks > 1 and 0 < last_chunk < stream_floor:
                st["sub_floor_tail_chunks"] += 1
            if m == "equal" and ch != today_chunk(seg, max_chunk):
                st["equal_adopted"] += 1
            st["chunk_sizes"].append(float(ch))

    summary: dict[str, Any] = {
        "scope": CHUNK_MODEL_SCOPE,
        "scope_note": (
            "Parity covers the pure functions in include/strata/prefill/equal_cut_rule.hpp on "
            "seg_tokens = max(0, read_tokens - 1) above --short-read; live engine chunk selection "
            "also depends on equal_cut::pick(env, one_gpu), VRAM slot loan fit (loan_ok / keep_equal), "
            "and live Prefill::stream_all_min_tokens()."
        ),
        "params": {
            "max_chunk": max_chunk,
            "stream_floor": stream_floor,
            "short_read": short_read,
            "cut": cut,
        },
        "short_read_segments": short_read_segments,
        "batched_segments": batched_segments,
        "declined_equal_segments": declined_count,
        "modes": {},
    }
    for m, st in per_mode.items():
        summary["modes"][m] = {
            "total_chunks": st["total_chunks"],
            "sub_floor_tail_chunks": st["sub_floor_tail_chunks"],
            "equal_adopted": st["equal_adopted"],
            "chunk_size_quantiles": summarize_quantiles(st["chunk_sizes"]),
        }
    return summary


# ------------------------------------------------------------------------------
# Exact mirror of include/strata/program/conv_cache.hpp:35-119
# ------------------------------------------------------------------------------


def eviction_victim(
    stamps: list[int],
    cap: int,
    tail: list[bool] | None = None,
    pinned: list[bool] | None = None,
) -> int:
    """Exact mirror of strata::program::conv_cache::eviction_victim."""
    n = len(stamps)
    if cap < 2 or n < 2:
        return 0
    if pinned is None:
        if tail is not None:
            newest = 0
            for i in range(1, n):
                if stamps[i] > stamps[newest]:
                    newest = i
            for i in range(1, n):
                if tail[i] and i != newest:
                    return i
        v = 1
        for i in range(2, n):
            if stamps[i] < stamps[v]:
                v = i
        return v

    newest = 0
    for i in range(1, n):
        if stamps[i] > stamps[newest]:
            newest = i
    if tail is not None:
        for i in range(1, n):
            if tail[i] and not pinned[i] and i != newest:
                return i
    v = n
    for i in range(1, n):
        if not pinned[i] and (v == n or stamps[i] < stamps[v]):
            v = i
    if v != n:
        return v
    v = 1
    for i in range(2, n):
        if stamps[i] < stamps[v]:
            v = i
    return v


def spread_victim(
    lens: list[int],
    stamps: list[int],
    cap: int,
    tail: list[bool] | None = None,
    pinned: list[bool] | None = None,
) -> int:
    """Exact mirror of strata::program::conv_cache::spread_victim."""
    n = len(stamps)
    if n >= 3 and cap >= 2:
        def candidate(idx: int) -> bool:
            return not (pinned is not None and pinned[idx])

        if tail is not None:
            for i in range(1, n - 1):
                if tail[i] and candidate(i):
                    return i
        v = n
        best = 0.0
        for i in range(1, n - 1):
            if not candidate(i):
                continue
            denom = float(lens[n - 1] - lens[i - 1])
            gap = float(lens[i + 1] - lens[i - 1]) / denom if denom != 0.0 else 0.0
            if v == n or gap < best:
                v = i
                best = gap
        if v != n:
            return v
    return eviction_victim(stamps, cap, tail, pinned)


def reuse_after_edit(spread: bool, root: int, turn: int, turns: int, cap: int, back: int) -> int:
    """Exact mirror of reuse_after_edit() from src/program/conv_cache_test.cpp:36-54."""
    lens = [root]
    stamps = [1]
    for t in range(1, turns + 1):
        lens.append(root + t * turn)
        stamps.append(t + 1)
        while len(lens) > cap:
            v = spread_victim(lens, stamps, cap, None, None) if spread else eviction_victim(stamps, cap)
            del lens[v]
            del stamps[v]
    edit = lens[-1] - back
    reuse = 0
    for length in lens:
        if length <= edit:
            reuse = length
    return reuse


def replay_checkpoint_cache(
    records: list[TraceRecord],
    *,
    cap: int = DEFAULT_CACHE_SLOTS,
    policy: str = "compare",
    use_tail: bool = False,
    pin_prefixes: set[int] | None = None,
) -> dict[str, Any]:
    """Replay checkpoint chain retention on trace prompt lengths under lru / spread policies."""
    if cap < 1:
        raise ValueError(f"cap must be >= 1, got {cap}")
    pins = set(pin_prefixes or ())
    policies = ("lru", "spread") if policy == "compare" else (policy,)
    results: dict[str, Any] = {}

    for pol in policies:
        lens: list[int] = []
        stamps: list[int] = []
        tails: list[bool] = []
        pinned: list[bool] = []
        stamp_clock = 0
        evictions = 0
        simulated_reused = 0
        simulated_reread = 0
        edit_events = 0

        for rec in records:
            if rec.prompt_tokens <= 0:
                continue
            target_prefix = rec.prompt_tokens
            if rec.edit_back_tokens is not None and rec.edit_back_tokens > 0:
                target_prefix = max(0, rec.prompt_tokens - rec.edit_back_tokens)
                edit_events += 1
            elif rec.reused_tokens > 0 and lens and rec.reused_tokens < lens[-1]:
                target_prefix = rec.reused_tokens

            # Trim checkpoints longer than the shared prefix (chain invariant).
            best_reuse = 0
            best_idx = -1
            for idx, ck_len in enumerate(lens):
                if ck_len <= target_prefix and ck_len >= best_reuse:
                    best_reuse = ck_len
                    best_idx = idx
            if best_idx >= 0:
                stamp_clock += 1
                stamps[best_idx] = stamp_clock
                # Keep prefix chain up to target_prefix.
                keep = [i for i, l in enumerate(lens) if l <= target_prefix]
                lens = [lens[i] for i in keep]
                stamps = [stamps[i] for i in keep]
                tails = [tails[i] for i in keep]
                pinned = [pinned[i] for i in keep]
            else:
                lens.clear()
                stamps.clear()
                tails.clear()
                pinned.clear()

            simulated_reused += best_reuse
            simulated_reread += max(0, rec.prompt_tokens - best_reuse)

            # Save checkpoint at end of this prompt (or update stamp if already present).
            stamp_clock += 1
            is_tail_flag = bool(use_tail and rec.is_tail)
            is_pinned_flag = (rec.prompt_tokens in pins) or (
                rec.pin_tokens is not None and rec.pin_tokens == rec.prompt_tokens
            )
            if lens and lens[-1] == rec.prompt_tokens:
                stamps[-1] = stamp_clock
                tails[-1] = is_tail_flag
                pinned[-1] = pinned[-1] or is_pinned_flag
            else:
                lens.append(rec.prompt_tokens)
                stamps.append(stamp_clock)
                tails.append(is_tail_flag)
                pinned.append(is_pinned_flag)

            while len(lens) > cap:
                tail_arg = tails if any(tails) else None
                pin_arg = pinned if any(pinned) else None
                v = (
                    spread_victim(lens, stamps, cap, tail_arg, pin_arg)
                    if pol == "spread"
                    else eviction_victim(stamps, cap, tail_arg, pin_arg)
                )
                del lens[v]
                del stamps[v]
                del tails[v]
                del pinned[v]
                evictions += 1

        results[pol] = {
            "final_checkpoints": list(lens),
            "evictions": evictions,
            "simulated_reused_tokens": simulated_reused,
            "simulated_reread_tokens": simulated_reread,
            "edit_events": edit_events,
        }

    return {
        "cap": cap,
        "policy": policy,
        "use_tail": use_tail,
        "pin_prefixes": sorted(pins),
        "policies": results,
    }


# ------------------------------------------------------------------------------
# End-to-end record analytics
# ------------------------------------------------------------------------------


def analyze_records(
    records: list[TraceRecord],
    *,
    unmatched_lines: int = 0,
    long_prompt_min: int = 4096,
    decode_min: int = 128,
    include_cancelled: bool = False,
    max_chunk: int = DEFAULT_MAX_CHUNK,
    stream_floor: int = DEFAULT_STREAM_FLOOR,
    short_read: int = DEFAULT_SHORT_READ,
    cut: str = "compare",
    cache_replay: bool = False,
    cache_slots: int = DEFAULT_CACHE_SLOTS,
    cache_policy: str = "compare",
    use_tail: bool = False,
    pin_prefixes: set[int] | None = None,
) -> dict[str, Any]:
    completed = [r for r in records if r.gen_tokens >= 1 and r.cancelled is not True]
    cancelled = [r for r in records if r.cancelled is True]
    zero_gen = [r for r in records if r.gen_tokens == 0 and r.cancelled is not True]

    prefill_pool = list(completed) + (list(cancelled) if include_cancelled else [])

    long_prompt_vals = [r.prefill_tok_s for r in prefill_pool if r.read_tokens >= long_prompt_min and r.read_ms > 0.0]
    decode_vals = [r.decode_tok_s for r in completed if r.gen_tokens >= decode_min and r.decode_ms > 0.0]

    bucket_defs = (
        ("<1024", 0, 1023),
        ("1024-4095", 1024, 4095),
        ("4096-32767", 4096, 32767),
        (">=32768", 32768, None),
    )
    read_buckets: dict[str, Any] = {}
    for label, lo, hi in bucket_defs:
        vals = [
            r.prefill_tok_s
            for r in prefill_pool
            if r.read_ms > 0.0 and r.read_tokens >= lo and (hi is None or r.read_tokens <= hi)
        ]
        read_buckets[label] = summarize_quantiles(vals)

    total_prompt_tokens = sum(r.prompt_tokens for r in completed)
    total_reused_tokens = sum(r.reused_tokens for r in completed)
    warm_reqs = [r for r in completed if r.reused_tokens > 0]
    cold_reqs = [r for r in completed if r.reused_tokens == 0]

    mtp_acc = sum(r.draft_accepted for r in completed if r.draft_accepted is not None)
    mtp_off = sum(r.draft_offered for r in completed if r.draft_offered is not None)
    mtp_reqs = sum(1 for r in completed if r.draft_offered is not None and r.draft_offered > 0)

    out: dict[str, Any] = {
        "chunk_model_scope": CHUNK_MODEL_SCOPE,
        "counts": {
            "total_requests": len(completed),
            "completed_requests": len(completed),
            "cancelled_requests": len(cancelled),
            "zero_gen_requests": len(zero_gen),
            "total_parsed_records": len(completed) + len(cancelled) + len(zero_gen),
            "cancelled_read_tokens": sum(r.read_tokens for r in cancelled),
            "unmatched_lines": unmatched_lines,
            "include_cancelled_in_prefill": include_cancelled,
        },
        "long_prompt_tok_s": summarize_quantiles(long_prompt_vals),
        "decode_tok_s": summarize_quantiles(decode_vals),
        "read_size_buckets_tok_s": read_buckets,
        "prefix_hit": {
            "total_prompt_tokens": total_prompt_tokens,
            "total_reused_tokens": total_reused_tokens,
            "token_prefix_hit_rate": round(total_reused_tokens / total_prompt_tokens, 6)
            if total_prompt_tokens > 0
            else 0.0,
            "request_prefix_hit_rate": round(len(warm_reqs) / len(completed), 6) if completed else 0.0,
            "cold_start": {
                "n": len(cold_reqs),
                "read_ms": summarize_quantiles([r.read_ms for r in cold_reqs if r.read_ms > 0.0]),
                "prefill_tok_s": summarize_quantiles([r.prefill_tok_s for r in cold_reqs if r.read_ms > 0.0]),
            },
            "warm_prefix": {
                "n": len(warm_reqs),
                "read_ms": summarize_quantiles([r.read_ms for r in warm_reqs if r.read_ms > 0.0]),
                "prefill_tok_s": summarize_quantiles([r.prefill_tok_s for r in warm_reqs if r.read_ms > 0.0]),
            },
        },
        "mtp_acceptance": {
            "requests_with_drafts": mtp_reqs,
            "accepted": mtp_acc,
            "offered": mtp_off,
            "rate": round(mtp_acc / mtp_off, 6) if mtp_off > 0 else None,
        },
        "chunk_simulation": simulate_chunking(
            prefill_pool,
            max_chunk=max_chunk,
            stream_floor=stream_floor,
            short_read=short_read,
            cut=cut,
        ),
    }

    if cache_replay:
        out["cache_replay"] = replay_checkpoint_cache(
            completed,
            cap=cache_slots,
            policy=cache_policy,
            use_tail=use_tail,
            pin_prefixes=pin_prefixes,
        )

    return out


def _format_text(rep: dict[str, Any]) -> str:
    c = rep["counts"]
    lp = rep["long_prompt_tok_s"]
    dec = rep["decode_tok_s"]
    ph = rep["prefix_hit"]
    mtp = rep["mtp_acceptance"]
    cs = rep["chunk_simulation"]

    lines = [
        f"Trace summary: completed={c['completed_requests']} cancelled={c['cancelled_requests']} "
        f"zero_gen={c['zero_gen_requests']} total={c['total_parsed_records']} unmatched_lines={c['unmatched_lines']}",
        f"  Long-prompt tok/s (n={lp['n']}): med_lower={lp['median_lower']} med_mid={lp['median_midpoint']} "
        f"p10={lp['p10']} p90={lp['p90']} max={lp['max']}",
        f"  Decode tok/s      (n={dec['n']}): med_lower={dec['median_lower']} med_mid={dec['median_midpoint']} "
        f"p10={dec['p10']} p90={dec['p90']} max={dec['max']}",
        f"  Prefix hit: token_rate={ph['token_prefix_hit_rate']:.4f} request_rate={ph['request_prefix_hit_rate']:.4f} "
        f"(cold={ph['cold_start']['n']}, warm={ph['warm_prefix']['n']})",
        f"  MTP drafts: accepted={mtp['accepted']} / offered={mtp['offered']} rate={mtp['rate']}",
        f"  Chunk model ({cs['scope']}): batched={cs['batched_segments']} short_read={cs['short_read_segments']} "
        f"declined_equal={cs['declined_equal_segments']}",
    ]
    for mode_name, ms in cs["modes"].items():
        lines.append(
            f"    cut={mode_name}: total_chunks={ms['total_chunks']} sub_floor_tails={ms['sub_floor_tail_chunks']} "
            f"equal_adopted={ms['equal_adopted']}"
        )
    if "cache_replay" in rep:
        cr = rep["cache_replay"]
        lines.append(f"  Cache replay (cap={cr['cap']}, tail={cr['use_tail']}):")
        for pol_name, ps in cr["policies"].items():
            lines.append(
                f"    policy={pol_name}: evictions={ps['evictions']} reused={ps['simulated_reused_tokens']} "
                f"reread={ps['simulated_reread_tokens']}"
            )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Offline prompt-cache prefix-hit and prefill-chunking trace analyzer. "
            f"Chunk simulation scope: {CHUNK_MODEL_SCOPE} (pure equal_cut_rule.hpp math only; "
            "live engine chunk choice also depends on equal_cut::pick, VRAM loan_ok/keep_equal, "
            "and runtime Prefill::stream_all_min_tokens())."
        )
    )
    ap.add_argument("inputs", nargs="+", type=Path, help="Input log or JSONL trace files (use '-' for stdin)")
    ap.add_argument("--long-prompt-min", type=int, default=4096, help="Min read_tokens for long-prompt stats (default: 4096)")
    ap.add_argument("--decode-min", type=int, default=128, help="Min gen_tokens for decode stats (default: 128)")
    ap.add_argument("--include-cancelled", action="store_true", help="Include cancelled reads in prefill quantiles")
    ap.add_argument("--max-chunk", type=int, default=DEFAULT_MAX_CHUNK, help=f"Max prefill chunk tokens (default: {DEFAULT_MAX_CHUNK})")
    ap.add_argument("--stream-floor", type=int, default=DEFAULT_STREAM_FLOOR, help=f"Stream floor tokens (default: {DEFAULT_STREAM_FLOOR})")
    ap.add_argument("--short-read", type=int, default=DEFAULT_SHORT_READ, help=f"Short-read verify window threshold (default: {DEFAULT_SHORT_READ})")
    ap.add_argument("--cut", choices=("today", "equal", "opt_in", "compare"), default="compare", help="Chunk cut mode (default: compare)")
    ap.add_argument("--cache-replay", action="store_true", help="Replay conversation-cache checkpoint retention")
    ap.add_argument("--cache-slots", type=int, default=DEFAULT_CACHE_SLOTS, help=f"Checkpoint slot cap (default: {DEFAULT_CACHE_SLOTS})")
    ap.add_argument("--cache-policy", choices=("lru", "spread", "compare"), default="compare", help="Cache eviction policy (default: compare)")
    ap.add_argument("--prompt-cache-tail", action="store_true", help="Honor per-record is_tail flags during cache replay")
    ap.add_argument("--pin-prefix", action="append", default=[], help="Pin checkpoint token length (repeatable or comma-separated)")
    ap.add_argument("--format", choices=("text", "json"), default="text", help="Output format (default: text)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.cache_slots < 1:
        print(f"error: --cache-slots must be >= 1 (got {args.cache_slots})", file=sys.stderr)
        return 2
    if args.max_chunk < 1:
        print(f"error: --max-chunk must be >= 1 (got {args.max_chunk})", file=sys.stderr)
        return 2
    if args.stream_floor < 0 or args.short_read < 0 or args.long_prompt_min < 0 or args.decode_min < 0:
        print("error: token thresholds must be >= 0", file=sys.stderr)
        return 2

    pin_set: set[int] = set()
    for raw_pin in args.pin_prefix:
        for tok in raw_pin.split(","):
            tok = tok.strip()
            if tok:
                val = _safe_int(tok)
                if val is None or val < 0:
                    print(f"error: invalid --pin-prefix integer: {tok!r}", file=sys.stderr)
                    return 2
                pin_set.add(val)

    all_lines: list[str] = []
    for p in args.inputs:
        if str(p) == "-":
            all_lines.extend(sys.stdin.read().splitlines())
        else:
            if not p.is_file():
                print(f"error: input file not found: {p}", file=sys.stderr)
                return 2
            all_lines.extend(p.read_text(encoding="utf-8", errors="replace").splitlines())

    records, unmatched = parse_trace_lines(all_lines)
    if not records:
        print(f"error: no parseable trace records found ({unmatched} unmatched lines)", file=sys.stderr)
        return 1

    rep = analyze_records(
        records,
        unmatched_lines=unmatched,
        long_prompt_min=args.long_prompt_min,
        decode_min=args.decode_min,
        include_cancelled=args.include_cancelled,
        max_chunk=args.max_chunk,
        stream_floor=args.stream_floor,
        short_read=args.short_read,
        cut=args.cut,
        cache_replay=args.cache_replay,
        cache_slots=args.cache_slots,
        cache_policy=args.cache_policy,
        use_tail=args.prompt_cache_tail,
        pin_prefixes=pin_set,
    )

    if args.format == "json":
        print(json.dumps(rep, indent=2))
    else:
        print(_format_text(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
