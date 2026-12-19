#!/usr/bin/env bash
# nano-live Full 4-GPU Verification & Real-Checkpoint Benchmark Suite
#   Stage 1 (4 GPUs at 100% in parallel — 4x 1-GPU workers):
#     GPU 0: Wan2.1-T2V-1.3B 480p (1-GPU rungs)
#     GPU 1: Wan2.2-TI2V-5B 480p (1-GPU rungs incl. taew2_2 & fp8+tiny)
#     GPU 2: Wan2.2-TI2V-5B 720p (1-GPU rungs incl. taew2_2 & fp8+tiny)
#     GPU 3: 100-chunk VRAM drift + real UMT5 visual video audit (Causal3D vs TAEW22)
#   Stage 2 (4 GPUs at 100% in parallel — 2x 2-GPU workers):
#     GPU 0+1: Tier-2 CUDA suite (incl. 2-GPU POSIX SHM & FP8+Graph) + Wan2.1 2-GPU rungs
#     GPU 2+3: Wan2.2 480p & 720p 2-GPU rungs (disagg + fp8_disagg)
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PY="${PYTHON_BIN:-python3}"
OUT_DIR="${OUT_DIR:-${REPO}/bench_out}"
mkdir -p "${OUT_DIR}/parts" "${OUT_DIR}/visual_audit"

export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"

# Mandatory shared-node numeric GPU isolation (UUID -> numeric indices)
if [[ -n "${NVIDIA_VISIBLE_DEVICES:-}" && "${NVIDIA_VISIBLE_DEVICES}" != "all" ]]; then
  export CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v u="${NVIDIA_VISIBLE_DEVICES}" 'index(u,$2){out=(out?out",":"")$1} END{print out}')"
fi
IFS=',' read -r -a GPU_SLOTS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

echo "[NANOLIVE-4GPU] host=$(hostname) slots=${GPU_SLOTS[*]} start=$(date -Is)"
if [[ "${#GPU_SLOTS[@]}" -lt 4 ]]; then
  echo "[ERROR] Expected 4 allocated GPU slots, got ${#GPU_SLOTS[@]}: ${GPU_SLOTS[*]}" >&2
  exit 1
fi

if [[ -n "${NVIDIA_VISIBLE_DEVICES:-}" && "${NVIDIA_VISIBLE_DEVICES}" != "all" ]]; then
  nvidia-smi -i "${NVIDIA_VISIBLE_DEVICES}" --query-gpu=index,name,memory.total,driver_version --format=csv
else
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
fi

: "${WAN21_DIT:?Set WAN21_DIT to Wan2.1-T2V-1.3B checkpoint path}"
: "${WAN21_VAE:?Set WAN21_VAE to Wan2.1_VAE.pth path}"
: "${WAN22_DIT:?Set WAN22_DIT to Wan2.2-TI2V-5B transformer path}"
: "${WAN22_VAE:?Set WAN22_VAE to Wan2.2_VAE.pth path}"
: "${TAEW22_VAE:?Set TAEW22_VAE to taew2_2.pth path}"
WAN22_TEXT_ENC="${WAN22_TEXT_ENC:-}"
WAN22_TOKENIZER="${WAN22_TOKENIZER:-}"

# ---------------- STAGE 1: 4x 1-GPU PARALLEL WORKERS ----------------
echo "=== [STAGE 1] Launching 4 concurrent 1-GPU workers across slots ${GPU_SLOTS[*]} ==="

(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[0]}"
  echo "[S1-GPU0] Wan2.1-1.3B 480p 1-GPU rungs start=$(date -Is)"
  "$PY" -u bench.py \
    --preset wan21_1_3b --model-path "$WAN21_DIT" --vae-path "$WAN21_VAE" \
    --device cuda:0 --dtype bf16 --height 480 --width 832 \
    --rungs m0_sync,m1_cuda_graph,m1_fp8,m1_dual_stream,m2_rolling_fifo \
    --warmup 4 --iters 12 --output-json "${OUT_DIR}/parts/wan21_480_1gpu.json"
  echo "[S1-GPU0] DONE $(date -Is)"
) > "${OUT_DIR}/s1_gpu0_wan21.log" 2>&1 &
P0=$!

sleep 12
(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[1]}"
  echo "[S1-GPU1] Wan2.2-5B 480p 1-GPU rungs start=$(date -Is)"
  "$PY" -u bench.py \
    --preset wan22_5b --model-path "$WAN22_DIT" --vae-path "$WAN22_VAE" --tiny-vae-path "$TAEW22_VAE" \
    --device cuda:0 --dtype bf16 --height 480 --width 864 \
    --rungs m0_sync,m1_cuda_graph,m1_fp8,m1_dual_stream,m1_tiny_vae,m1_fp8_tiny_vae,m2_rolling_fifo \
    --warmup 4 --iters 12 --output-json "${OUT_DIR}/parts/wan22_480_1gpu.json"
  echo "[S1-GPU1] DONE $(date -Is)"
) > "${OUT_DIR}/s1_gpu1_wan22_480.log" 2>&1 &
P1=$!

sleep 12
(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[2]}"
  echo "[S1-GPU2] Wan2.2-5B 720p 1-GPU rungs start=$(date -Is)"
  "$PY" -u bench.py \
    --preset wan22_5b --model-path "$WAN22_DIT" --vae-path "$WAN22_VAE" --tiny-vae-path "$TAEW22_VAE" \
    --device cuda:0 --dtype bf16 --height 704 --width 1280 \
    --rungs m0_sync,m1_cuda_graph,m1_fp8,m1_dual_stream,m1_tiny_vae,m1_fp8_tiny_vae,m2_rolling_fifo \
    --warmup 4 --iters 10 --output-json "${OUT_DIR}/parts/wan22_720_1gpu.json"
  echo "[S1-GPU2] DONE $(date -Is)"
) > "${OUT_DIR}/s1_gpu2_wan22_720.log" 2>&1 &
P2=$!

sleep 12
(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[3]}"
  echo "[S1-GPU3] 100-chunk drift + visual audit start=$(date -Is)"
  "$PY" -u bench.py \
    --preset wan21_1_3b --model-path "$WAN21_DIT" --vae-path "$WAN21_VAE" \
    --device cuda:0 --dtype bf16 --height 480 --width 832 \
    --rungs m1_dual_stream --warmup 4 --iters 100 \
    --output-json "${OUT_DIR}/wan21_1_3b_100chunk_drift.json"
  if [[ -n "$WAN22_TEXT_ENC" ]]; then
    "$PY" -u scripts/visual_audit.py \
      --model-path "$WAN22_DIT" --vae-path "$WAN22_VAE" --tiny-vae-path "$TAEW22_VAE" \
      --text-encoder-path "$WAN22_TEXT_ENC" ${WAN22_TOKENIZER:+--tokenizer-path "$WAN22_TOKENIZER"} \
      --device cuda:0 --height 480 --width 864 --num-chunks 4 --num-steps 20 \
      --out-dir "${OUT_DIR}/visual_audit"
  fi
  echo "[S1-GPU3] DONE $(date -Is)"
) > "${OUT_DIR}/s1_gpu3_drift_visual.log" 2>&1 &
P3=$!

FAIL=0
for pid in "$P0" "$P1" "$P2" "$P3"; do
  wait "$pid" || FAIL=1
done
if [[ "$FAIL" -ne 0 ]]; then
  echo "[ERROR] Stage 1 failed (exit=${FAIL})" >&2
  exit "$FAIL"
fi

# ---------------- STAGE 2: 2x 2-GPU PARALLEL WORKERS ----------------
echo "=== [STAGE 2] Launching 2 concurrent 2-GPU workers (${GPU_SLOTS[0]},${GPU_SLOTS[1]} and ${GPU_SLOTS[2]},${GPU_SLOTS[3]}) ==="

(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[0]},${GPU_SLOTS[1]}"
  echo "[S2-GPU01] Tier-2 CUDA suite + Wan2.1 2-GPU rungs start=$(date -Is)"
  "$PY" -u -m unittest tests.test_cuda_tier2 -v
  "$PY" -u bench.py \
    --preset wan21_1_3b --model-path "$WAN21_DIT" --vae-path "$WAN21_VAE" \
    --device cuda:0 --vae-device cuda:1 --dtype bf16 --height 480 --width 832 \
    --rungs m0_sync,m1_disagg_vae,m1_fp8_disagg \
    --warmup 4 --iters 12 --output-json "${OUT_DIR}/parts/wan21_480_2gpu.json"
  echo "[S2-GPU01] DONE $(date -Is)"
) > "${OUT_DIR}/s2_gpu01_tests_wan21.log" 2>&1 &
Q0=$!

sleep 12
(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[2]},${GPU_SLOTS[3]}"
  echo "[S2-GPU23] Wan2.2 480p & 720p 2-GPU rungs start=$(date -Is)"
  "$PY" -u bench.py \
    --preset wan22_5b --model-path "$WAN22_DIT" --vae-path "$WAN22_VAE" \
    --device cuda:0 --vae-device cuda:1 --dtype bf16 --height 480 --width 864 \
    --rungs m0_sync,m1_disagg_vae,m1_fp8_disagg \
    --warmup 4 --iters 12 --output-json "${OUT_DIR}/parts/wan22_480_2gpu.json"
  "$PY" -u bench.py \
    --preset wan22_5b --model-path "$WAN22_DIT" --vae-path "$WAN22_VAE" \
    --device cuda:0 --vae-device cuda:1 --dtype bf16 --height 704 --width 1280 \
    --rungs m0_sync,m1_disagg_vae,m1_fp8_disagg \
    --warmup 4 --iters 10 --output-json "${OUT_DIR}/parts/wan22_720_2gpu.json"
  echo "[S2-GPU23] DONE $(date -Is)"
) > "${OUT_DIR}/s2_gpu23_wan22_2gpu.log" 2>&1 &
Q1=$!

wait "$Q0" || FAIL=1
wait "$Q1" || FAIL=1
if [[ "$FAIL" -ne 0 ]]; then
  echo "[ERROR] Stage 2 failed (exit=${FAIL})" >&2
  exit "$FAIL"
fi

# Merge Stage 1 + Stage 2 JSONs in canonical ladder order
"$PY" - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
order = [
    "m0_sync", "m1_cuda_graph", "m1_fp8", "m1_dual_stream",
    "m1_disagg_vae", "m1_fp8_disagg", "m1_tiny_vae", "m1_fp8_tiny_vae", "m2_rolling_fifo",
]
pairs = [
    ("wan21_480_1gpu.json", "wan21_480_2gpu.json", "wan21_1_3b_480p.json"),
    ("wan22_480_1gpu.json", "wan22_480_2gpu.json", "wan22_5b_480p.json"),
    ("wan22_720_1gpu.json", "wan22_720_2gpu.json", "wan22_5b_720p.json"),
]
for p1, p2, dst in pairs:
    d1 = json.loads((out_dir / "parts" / p1).read_text())
    d2 = json.loads((out_dir / "parts" / p2).read_text())
    by_rung = {r["rung"]: r for r in d1["results"]}
    for r in d2["results"]:
        if r["rung"] != "m0_sync":
            by_rung[r["rung"]] = r
    d1["results"] = [by_rung[k] for k in order if k in by_rung]
    (out_dir / dst).write_text(json.dumps(d1, indent=2), encoding="utf-8")
    print(f"[MERGE] wrote {dst} ({len(d1['results'])} rungs)")
PY

echo "[NANOLIVE-4GPU] ALL STAGES PASSED end=$(date -Is)"
