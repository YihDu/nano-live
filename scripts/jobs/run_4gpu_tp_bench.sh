#!/usr/bin/env bash
# nano-live 4-GPU NVLink Tensor Parallelism (TP=2+SplitVAE, TP=4) & Multi-Stream Batch Scaling
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PY="${PYTHON_BIN:-python3}"
TORCHRUN="${TORCHRUN_BIN:-$(dirname "$PY")/torchrun}"
OUT_DIR="${OUT_DIR:-${REPO}/bench_out_tp}"
mkdir -p "$OUT_DIR"

export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$REPO"

# Mandatory shared-node numeric GPU isolation (UUID -> numeric indices)
if [[ -n "${NVIDIA_VISIBLE_DEVICES:-}" && "${NVIDIA_VISIBLE_DEVICES}" != "all" ]]; then
  export CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v u="${NVIDIA_VISIBLE_DEVICES}" 'index(u,$2){out=(out?out",":"")$1} END{print out}')"
fi
IFS=',' read -r -a GPU_SLOTS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
echo "[POD-B-TP] host=$(hostname) slots=${GPU_SLOTS[*]} start=$(date -Is)"
if [[ "${#GPU_SLOTS[@]}" -lt 4 ]]; then
  echo "[ERROR] Expected 4 allocated GPU slots, got ${#GPU_SLOTS[@]}" >&2
  exit 1
fi
nvidia-smi -i "${NVIDIA_VISIBLE_DEVICES:-0,1,2,3}" --query-gpu=index,name,memory.total --format=csv || true

: "${WAN21_DIT:?Set WAN21_DIT}"
: "${WAN21_VAE:?Set WAN21_VAE}"
: "${WAN22_DIT:?Set WAN22_DIT}"
: "${WAN22_VAE:?Set WAN22_VAE}"
: "${TAEW22_VAE:?Set TAEW22_VAE}"

# Stage 1 (4/4 GPUs): GPUs 0,1,2 = TP=2 DiT + GPU2 Split VAE | GPU 3 = Multi-Stream Batch Scaling
(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[0]},${GPU_SLOTS[1]},${GPU_SLOTS[2]}"
  echo "[B-S1-012] Wan2.2-5B 720p TP=2 + Split VAE start=$(date -Is)"
  "$TORCHRUN" --standalone --nproc_per_node=2 --master_port=29611 \
    scripts/bench_tp_and_batch.py --mode tp \
    --preset wan22_5b --model-path "$WAN22_DIT" --vae-path "$WAN22_VAE" \
    --vae-backend causal3d --vae-device cuda:2 --cuda-graph \
    --height 704 --width 1280 --warmup 4 --iters 10 \
    --output-json "${OUT_DIR}/tp2_split_wan22_720p.json"
  echo "[B-S1-012] Wan2.2-5B 480p TP=2 + Split VAE start=$(date -Is)"
  "$TORCHRUN" --standalone --nproc_per_node=2 --master_port=29612 \
    scripts/bench_tp_and_batch.py --mode tp \
    --preset wan22_5b --model-path "$WAN22_DIT" --vae-path "$WAN22_VAE" \
    --vae-backend causal3d --vae-device cuda:2 --cuda-graph \
    --height 480 --width 864 --warmup 4 --iters 10 \
    --output-json "${OUT_DIR}/tp2_split_wan22_480p.json"
  echo "[B-S1-012] DONE $(date -Is)"
) > "${OUT_DIR}/b_s1_tp2_split.log" 2>&1 &
PB0=$!

sleep 12
(
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[3]}"
  echo "[B-S1-3] Multi-Stream Batch Scaling start=$(date -Is)"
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
  "$PY" -u scripts/bench_tp_and_batch.py --mode batch \
    --preset wan21_1_3b --model-path "$WAN21_DIT" --vae-path "$WAN21_VAE" \
    --vae-backend causal3d --device cuda:0 --height 480 --width 832 \
    --batches 1,2,4 --cuda-graph --warmup 3 --iters 8 \
    --output-json "${OUT_DIR}/batch_wan21_480p.json"
  echo "[B-S1-3] DONE $(date -Is)"
) > "${OUT_DIR}/b_s1_batch.log" 2>&1 &
PB1=$!

FAIL=0
wait "$PB0" || FAIL=1
wait "$PB1" || FAIL=1
if [[ "$FAIL" -ne 0 ]]; then
  echo "[ERROR] Pod B Stage 1 failed" >&2
  exit "$FAIL"
fi

# Stage 2 (4/4 GPUs): TP=4 Wan2.2-5B 720p (Tiny + Causal3D) & TP=2 Wan2.1 480p
export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[0]},${GPU_SLOTS[1]},${GPU_SLOTS[2]},${GPU_SLOTS[3]}"
echo "[B-S2-0123] Wan2.2-5B 720p TP=4 (Tiny + Causal3D) start=$(date -Is)"
"$TORCHRUN" --standalone --nproc_per_node=4 --master_port=29621 \
  scripts/bench_tp_and_batch.py --mode tp \
  --preset wan22_5b --model-path "$WAN22_DIT" --tiny-vae-path "$TAEW22_VAE" \
  --vae-backend tiny --cuda-graph \
  --height 704 --width 1280 --warmup 4 --iters 10 \
  --output-json "${OUT_DIR}/tp4_tiny_wan22_720p.json" > "${OUT_DIR}/b_s2_tp4_tiny.log" 2>&1
"$TORCHRUN" --standalone --nproc_per_node=4 --master_port=29622 \
  scripts/bench_tp_and_batch.py --mode tp \
  --preset wan22_5b --model-path "$WAN22_DIT" --vae-path "$WAN22_VAE" \
  --vae-backend causal3d --cuda-graph \
  --height 704 --width 1280 --warmup 4 --iters 10 \
  --output-json "${OUT_DIR}/tp4_causal3d_wan22_720p.json" > "${OUT_DIR}/b_s2_tp4_causal3d.log" 2>&1

export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[0]},${GPU_SLOTS[1]}"
"$TORCHRUN" --standalone --nproc_per_node=2 --master_port=29623 \
  scripts/bench_tp_and_batch.py --mode tp \
  --preset wan21_1_3b --model-path "$WAN21_DIT" --vae-path "$WAN21_VAE" \
  --vae-backend causal3d --cuda-graph \
  --height 480 --width 832 --warmup 4 --iters 10 \
  --output-json "${OUT_DIR}/tp2_wan21_480p.json" > "${OUT_DIR}/b_s2_tp2_wan21.log" 2>&1

echo "[POD-B-TP] ALL DONE end=$(date -Is)"
