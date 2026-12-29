#!/usr/bin/env bash
# Path-neutral direct engine launcher for Strata Photon (128K context, q8g IQ3_S).
# Expects caller-supplied paths via environment variables.
#
# `strata --serve` speaks Strata's resident stdin/stdout engine protocol.
# To expose an OpenAI/Anthropic-compatible HTTP API bound to 127.0.0.1:8091, run:
#   python3 -m serve.server --engine strata --config <strata-config.json> --host 127.0.0.1 --port 8091
set -euo pipefail

STRATA_BIN="${STRATA_BIN:-./build/cuda-compile/strata}"
STRATA_MODEL_GGUF="${STRATA_MODEL_GGUF:-./models/Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-IQ3_S-00001-of-00002.gguf}"
STRATA_PACK_DIR="${STRATA_PACK_DIR-./models/pack-q8g-iq3s}"
STRATA_CTX="${STRATA_CTX:-131072}"

# Zen 5 AVX-512 VBMI 2-plane lattice LUTs + 2-row fused Gate+Up ASM kernel (0.000 ULP)
export STRATA_IQ512_FUSED_MIN="${STRATA_IQ512_FUSED_MIN:-1}"
export STRATA_IQ512_FUSED_MAX="${STRATA_IQ512_FUSED_MAX:-8}"
export STRATA_IQ512_FUSED_TYPES="${STRATA_IQ512_FUSED_TYPES:-18,21,22}"

# AMD MONITORX/MWAITX hardware C-state worker parking (0 disables)
export STRATA_POOL_MWAITX="${STRATA_POOL_MWAITX:-24000}"

# Closed-loop Linux /sys/class/hwmon NVMe Composite shard-load thermal cap (1.5 C hysteresis, 15 s max pause before paced fallback)
export STRATA_ARENA_MAX_NVME_C="${STRATA_ARENA_MAX_NVME_C:-72.0}"
export STRATA_ARENA_MAX_PAUSE_SEC="${STRATA_ARENA_MAX_PAUSE_SEC:-15.0}"
export STRATA_ARENA_CHUNK_SLEEP_MS="${STRATA_ARENA_CHUNK_SLEEP_MS:-0}"

if [[ ! -x "${STRATA_BIN}" ]]; then
    printf 'error: STRATA_BIN not executable at %s\n' "${STRATA_BIN}" >&2
    exit 1
fi
if [[ ! -f "${STRATA_MODEL_GGUF}" ]]; then
    printf 'error: STRATA_MODEL_GGUF not found at %s\n' "${STRATA_MODEL_GGUF}" >&2
    exit 1
fi

cmd=(
    "${STRATA_BIN}"
    --native "${STRATA_MODEL_GGUF}"
    --max-context "${STRATA_CTX}"
    --serve
)
if [[ -n "${STRATA_PACK_DIR}" ]]; then
    if [[ ! -d "${STRATA_PACK_DIR}" ]]; then
        printf 'error: STRATA_PACK_DIR not found at %s\n' "${STRATA_PACK_DIR}" >&2
        exit 1
    fi
    cmd+=(--pack "${STRATA_PACK_DIR}")
fi

exec "${cmd[@]}" "$@"
