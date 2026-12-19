#!/usr/bin/env bash
# nano-live Exclusive 8-GPU H20Z Full Verification, TP=2/4 NVLink, Batch Scaling & Visual Audit
#   Stage 1 (8/8 GPUs simultaneously):
#     GPU 0:   Wan2.1-1.3B 480p 1-GPU rungs + B=1,2,4 batch scaling
#     GPU 1:   Wan2.2-5B 480p 1-GPU rungs (incl. m1_fp8_tiny_vae -> 60+ FPS)
#     GPU 2:   Wan2.2-5B 720p 1-GPU rungs (incl. m1_fp8_tiny_vae -> 24+ FPS 1-GPU 720p)
#     GPU 3:   Wan2.1 100-chunk VRAM drift + real UMT5 visual video audit (Causal3D vs TAEW22)
#     GPU 4+5: Tier-2 CUDA suite (5/5 tests incl. 2-GPU POSIX SHM & FP8+Graph) + Wan2.1 2-GPU Split VAE
#     GPU 6+7: Wan2.2 480p & 720p 2-GPU Split VAE (BF16 + Triton FP8)
#   Stage 2 (8/8 GPUs simultaneously):
#     GPU 0,1,2:   Wan2.2-5B 720p TP=2 DiT + GPU 2 Split VAE (lossless 3D VAE -> 24+ FPS target!)
#     GPU 3,4,5,6: Wan2.2-5B 720p TP=4 DiT (Causal3D + TAEW22) + Wan2.1-1.3B 480p TP=2
#     GPU 7:       Wan2.2-5B 480p Multi-Stream Batch Scaling (B=1,2,4,8 for Causal3D & TAEW22)
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PY="${PYTHON_BIN:-python3}"
TORCHRUN="${TORCHRUN_BIN:-$(dirname "$PY")/torchrun}"
OUT_DIR="${OUT_DIR:-${REPO}/bench_out_8gpu}"
mkdir -p "${OUT_DIR}/parts" "${OUT_DIR}/visual_audit"

export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"

if [[ -n "${NVIDIA_VISIBLE_DEVICES:-}" && "${NVIDIA_VISIBLE_DEVICES}" != "all" ]]; then
  export CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v u="${NVIDIA_VISIBLE_DEVICES}" 'index(u,$2){out=(out?out",":"")$1} END{print out}')"
fi
IFS=',' read -r -a GPU_SLOTS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

echo "[NANOLIVE-8GPU] host=$(hostname) slots=${GPU_SLOTS[*]} start=$(date -Is)"
if [[ "${#GPU_SLOTS[@]}" -lt 8 ]]; then
  echo "[ERROR] Expected 8 allocated GPU slots, got ${#GPU_SLOTS[@]}: ${GPU_SLOTS[*]}" >&2
  exit 1
fi

nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
nvidia-smi topo -m || true

: "${WAN21_DIT:?Set WAN21_DIT}"
: "${WAN21_VAE:?Set WAN21_VAE}"
: "${WAN22_DIT:?Set WAN22_DIT}"
: "${WAN22_VAE:?Set WAN22_VAE}"
: "${TAEW22_VAE:?Set TAEW22_VAE}"
WAN22_TEXT_ENC="${WAN22_TEXT_ENC:-}"
WAN22_TOKENIZER="${WAN22_TOKENIZER:-}"

# ==================== STAGE 1: ALL 8 GPUS ACTIVE ====================
echo "=== [STAGE 1] Launching 6 workers across all 8 GPUs ==="

(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[0]}"
  echo "[S1-GPU0] Wan2.1-1.3B 480p 1-GPU + Batch Scaling start=$(date -Is)"
  "$PY" -u bench.py \
    --preset wan21_1_3b --model-path "$WAN21_DIT" --vae-path "$WAN21_VAE" \
    --device cuda:0 --dtype bf16 --height 480 --width 832 \
    --rungs m0_sync,m1_cuda_graph,m1_fp8,m1_dual_stream,m2_rolling_fifo \
    --warmup 4 --iters 12 --output-json "${OUT_DIR}/parts/wan21_480_1gpu.json"
  "$PY" -u scripts/bench_tp_and_batch.py --mode batch \
    --preset wan21_1_3b --model-path "$WAN21_DIT" --vae-path "$WAN21_VAE" \
    --device cuda:0 --height 480 --width 832 --batches 1,2,4 --cuda-graph \
    --warmup 3 --iters 8 --output-json "${OUT_DIR}/batch_wan21_480p.json"
  echo "[S1-GPU0] DONE $(date -Is)"
) > "${OUT_DIR}/s1_gpu0_wan21.log" 2>&1 &
P0=$!

sleep 10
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

sleep 10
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

sleep 10
(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[3]}"
  echo "[S1-GPU3] 100-chunk drift + UMT5 visual audit start=$(date -Is)"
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

sleep 10
(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[4]},${GPU_SLOTS[5]}"
  echo "[S1-GPU45] Tier-2 CUDA Suite + Wan2.1 2-GPU Split VAE start=$(date -Is)"
  "$PY" -u -m unittest tests.test_cuda_tier2 -v
  "$PY" -u bench.py \
    --preset wan21_1_3b --model-path "$WAN21_DIT" --vae-path "$WAN21_VAE" \
    --device cuda:0 --vae-device cuda:1 --dtype bf16 --height 480 --width 832 \
    --rungs m0_sync,m1_disagg_vae,m1_fp8_disagg \
    --warmup 4 --iters 12 --output-json "${OUT_DIR}/parts/wan21_480_2gpu.json"
  echo "[S1-GPU45] DONE $(date -Is)"
) > "${OUT_DIR}/s1_gpu45_tier2_wan21.log" 2>&1 &
P4=$!

sleep 10
(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[6]},${GPU_SLOTS[7]}"
  echo "[S1-GPU67] Wan2.2 480p & 720p 2-GPU Split VAE start=$(date -Is)"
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
  echo "[S1-GPU67] DONE $(date -Is)"
) > "${OUT_DIR}/s1_gpu67_wan22_2gpu.log" 2>&1 &
P5=$!

FAIL=0
for pid in "$P0" "$P1" "$P2" "$P3" "$P4" "$P5"; do
  wait "$pid" || FAIL=1
done
if [[ "$FAIL" -ne 0 ]]; then
  echo "[ERROR] Stage 1 failed (exit=${FAIL})" >&2
  exit "$FAIL"
fi

# Merge Stage 1 single + 2-GPU JSONs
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

# ==================== STAGE 2: NVLINK TP=2/4 + SPLIT VAE + BATCH SCALING ====================
echo "=== [STAGE 2] Launching TP=2+SplitVAE (GPUs 0-2), TP=4 (GPUs 3-6), Batch Scaling (GPU 7) ==="

(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[0]},${GPU_SLOTS[1]},${GPU_SLOTS[2]}"
  echo "[S2-GPU012] Wan2.2-5B 720p TP=2 DiT + GPU2 Split VAE (lossless 3D VAE) start=$(date -Is)"
  "$TORCHRUN" --standalone --nproc_per_node=2 --master_port=29511 \
    scripts/bench_tp_and_batch.py --mode tp \
    --preset wan22_5b --model-path "$WAN22_DIT" --vae-path "$WAN22_VAE" \
    --vae-backend causal3d --vae-device cuda:2 --cuda-graph \
    --height 704 --width 1280 --warmup 4 --iters 10 \
    --output-json "${OUT_DIR}/tp2_split_wan22_720p.json"
  echo "[S2-GPU012] Wan2.2-5B 480p TP=2 DiT + GPU2 Split VAE start=$(date -Is)"
  "$TORCHRUN" --standalone --nproc_per_node=2 --master_port=29512 \
    scripts/bench_tp_and_batch.py --mode tp \
    --preset wan22_5b --model-path "$WAN22_DIT" --vae-path "$WAN22_VAE" \
    --vae-backend causal3d --vae-device cuda:2 --cuda-graph \
    --height 480 --width 864 --warmup 4 --iters 10 \
    --output-json "${OUT_DIR}/tp2_split_wan22_480p.json"
  echo "[S2-GPU012] DONE $(date -Is)"
) > "${OUT_DIR}/s2_gpu012_tp2_split.log" 2>&1 &
Q0=$!

sleep 12
(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[3]},${GPU_SLOTS[4]},${GPU_SLOTS[5]},${GPU_SLOTS[6]}"
  echo "[S2-GPU3456] Wan2.2-5B 720p TP=4 (Tiny VAE & Causal3D) start=$(date -Is)"
  "$TORCHRUN" --standalone --nproc_per_node=4 --master_port=29521 \
    scripts/bench_tp_and_batch.py --mode tp \
    --preset wan22_5b --model-path "$WAN22_DIT" --tiny-vae-path "$TAEW22_VAE" \
    --vae-backend tiny --cuda-graph \
    --height 704 --width 1280 --warmup 4 --iters 10 \
    --output-json "${OUT_DIR}/tp4_tiny_wan22_720p.json"
  "$TORCHRUN" --standalone --nproc_per_node=4 --master_port=29522 \
    scripts/bench_tp_and_batch.py --mode tp \
    --preset wan22_5b --model-path "$WAN22_DIT" --vae-path "$WAN22_VAE" \
    --vae-backend causal3d --cuda-graph \
    --height 704 --width 1280 --warmup 4 --iters 10 \
    --output-json "${OUT_DIR}/tp4_causal3d_wan22_720p.json"
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[3]},${GPU_SLOTS[4]}"
  echo "[S2-GPU34] Wan2.1-1.3B 480p TP=2 start=$(date -Is)"
  "$TORCHRUN" --standalone --nproc_per_node=2 --master_port=29523 \
    scripts/bench_tp_and_batch.py --mode tp \
    --preset wan21_1_3b --model-path "$WAN21_DIT" --vae-path "$WAN21_VAE" \
    --vae-backend causal3d --cuda-graph \
    --height 480 --width 832 --warmup 4 --iters 10 \
    --output-json "${OUT_DIR}/tp2_wan21_480p.json"
  echo "[S2-GPU3456] DONE $(date -Is)"
) > "${OUT_DIR}/s2_gpu3456_tp4.log" 2>&1 &
Q1=$!

sleep 12
(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[7]}"
  echo "[S2-GPU7] Wan2.2-5B 480p Multi-Stream Batch Scaling (B=1,2,4,8) start=$(date -Is)"
  "$PY" -u scripts/bench_tp_and_batch.py --mode batch \
    --preset wan22_5b --model-path "$WAN22_DIT" --vae-path "$WAN22_VAE" \
    --vae-backend causal3d --device cuda:0 --height 480 --width 864 \
    --batches 1,2,4 --cuda-graph --warmup 3 --iters 8 \
    --output-json "${OUT_DIR}/batch_wan22_480p_causal3d.json"
  "$PY" -u scripts/bench_tp_and_batch.py --mode batch \
    --preset wan22_5b --model-path "$WAN22_DIT" --tiny-vae-path "$TAEW22_VAE" \
    --vae-backend tiny --device cuda:0 --height 480 --width 864 \
    --batches 1,2,4,8 --cuda-graph --warmup 3 --iters 8 \
    --output-json "${OUT_DIR}/batch_wan22_480p_tiny.json"
  echo "[S2-GPU7] DONE $(date -Is)"
) > "${OUT_DIR}/s2_gpu7_batch.log" 2>&1 &
Q2=$!

for pid in "$Q0" "$Q1" "$Q2"; do
  wait "$pid" || FAIL=1
done

echo "[NANOLIVE-8GPU] ALL STAGES FINISHED (exit=${FAIL}) end=$(date -Is)"
exit "$FAIL"
