#!/usr/bin/env bash
# nano-live 4-GPU Tier-2 CUDA Verification & Real-Checkpoint SLO Ablation Suite
#   Worker A (GPU_SLOTS[0,1]): Tier-2 CUDA tests + Wan2.1-T2V-1.3B 480p (6 rungs) + 100-chunk drift + optional nsys
#   Worker B (GPU_SLOTS[2,3]): Wan2.2-TI2V-5B 480p & 720p (all 7 rungs incl. real taew2_2.pth & 2-GPU disagg)
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

REPO=/home/jovyan/projects/nano-live
PY=/home/jovyan/projects/Med-Edit/.pixi/envs/default/bin/python
OUT_DIR=/data/dyh/freewm/logs/nanolive_4gpu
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

echo "[NANOLIVE-4GPU] host=$(hostname) nvidia_visible=${NVIDIA_VISIBLE_DEVICES:-unset} cuda_visible=${CUDA_VISIBLE_DEVICES:-unset} slots=${GPU_SLOTS[*]} start=$(date -Is)"
if [[ "${#GPU_SLOTS[@]}" -lt 4 ]]; then
  echo "[ERROR] Expected 4 allocated GPU slots, got ${#GPU_SLOTS[@]}: ${GPU_SLOTS[*]}" >&2
  exit 1
fi

if [[ -n "${NVIDIA_VISIBLE_DEVICES:-}" && "${NVIDIA_VISIBLE_DEVICES}" != "all" ]]; then
  nvidia-smi -i "${NVIDIA_VISIBLE_DEVICES}" --query-gpu=index,name,memory.total,driver_version --format=csv
else
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
fi

WAN21_DIT=/data/models/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors
WAN21_VAE=/data/models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth
WAN22_DIT=/data/dyh/freewm/models/SolarWM-Wan2.2-5B/SolarWM-5B-base/transformer
WAN22_VAE=/data/dyh/freewm/models/SolarWM-Wan2.2-5B/SolarWM-5B-base/vae/Wan2.2_VAE.pth
TAEW22_VAE=/data/tmp/wm_weights/ABot-World-0-5B-LF/taew2_2.pth

run_worker_a() {
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[0]},${GPU_SLOTS[1]}"
  echo "[WORKER-A] GPUs=${CUDA_VISIBLE_DEVICES} start=$(date -Is)"

  echo "=== [WORKER-A 1/3] Tier-2 CUDA Unit & Kernel Parity Suite ==="
  "$PY" -u -m unittest tests.test_cuda_tier2 -v

  echo "=== [WORKER-A 2/3] Wan2.1-T2V-1.3B 480x832 6-Rung SLO Ablation Ladder ==="
  "$PY" -u bench.py \
    --preset wan21_1_3b \
    --model-path "$WAN21_DIT" \
    --vae-path "$WAN21_VAE" \
    --device cuda:0 --vae-device cuda:1 \
    --dtype bf16 --height 480 --width 832 \
    --chunk-frames 3 --sink-frames 3 --window-frames 9 \
    --warmup 4 --iters 12 --nvtx \
    --output-json "${OUT_DIR}/wan21_1_3b_480p.json"

  echo "=== [WORKER-A 3/3] Wan2.1-T2V-1.3B 100-Chunk Long-Horizon VRAM Drift ==="
  "$PY" -u bench.py \
    --preset wan21_1_3b \
    --model-path "$WAN21_DIT" \
    --vae-path "$WAN21_VAE" \
    --device cuda:0 --dtype bf16 --height 480 --width 832 \
    --chunk-frames 3 --sink-frames 3 --window-frames 9 \
    --rungs m1_dual_stream \
    --warmup 4 --iters 100 \
    --output-json "${OUT_DIR}/wan21_1_3b_100chunk_drift.json"

  if command -v nsys >/dev/null 2>&1; then
    echo "=== [WORKER-A BONUS] nsys CUDA-Graph Node Profile ==="
    nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
      --capture-range=cudaProfilerApi --capture-range-end=stop \
      --force-overwrite=true \
      -o "${OUT_DIR}/wan21_1_3b_dual_stream_steady" \
      "$PY" -u bench.py \
        --preset wan21_1_3b \
        --model-path "$WAN21_DIT" \
        --vae-path "$WAN21_VAE" \
        --device cuda:0 --dtype bf16 --height 480 --width 832 \
        --rungs m1_dual_stream --warmup 4 --iters 4 --nvtx --cuda-profiler
  fi
  echo "[WORKER-A] DONE end=$(date -Is)"
}

run_worker_b() {
  export CUDA_VISIBLE_DEVICES="${GPU_SLOTS[2]},${GPU_SLOTS[3]}"
  echo "[WORKER-B] GPUs=${CUDA_VISIBLE_DEVICES} start=$(date -Is)"

  echo "=== [WORKER-B 1/2] Wan2.2-TI2V-5B 480x864 7-Rung SLO Ablation (incl. taew2_2.pth & 2-GPU disagg) ==="
  "$PY" -u bench.py \
    --preset wan22_5b \
    --model-path "$WAN22_DIT" \
    --vae-path "$WAN22_VAE" \
    --tiny-vae-path "$TAEW22_VAE" \
    --device cuda:0 --vae-device cuda:1 \
    --dtype bf16 --height 480 --width 864 \
    --chunk-frames 3 --sink-frames 3 --window-frames 9 \
    --warmup 4 --iters 12 --nvtx \
    --output-json "${OUT_DIR}/wan22_5b_480p.json"

  echo "=== [WORKER-B 2/2] Wan2.2-TI2V-5B 704x1280 7-Rung SLO Ablation (incl. taew2_2.pth & 2-GPU disagg) ==="
  "$PY" -u bench.py \
    --preset wan22_5b \
    --model-path "$WAN22_DIT" \
    --vae-path "$WAN22_VAE" \
    --tiny-vae-path "$TAEW22_VAE" \
    --device cuda:0 --vae-device cuda:1 \
    --dtype bf16 --height 704 --width 1280 \
    --chunk-frames 3 --sink-frames 3 --window-frames 9 \
    --warmup 4 --iters 10 --nvtx \
    --output-json "${OUT_DIR}/wan22_5b_720p.json"

  echo "[WORKER-B] DONE end=$(date -Is)"
}

run_worker_a > "${OUT_DIR}/worker_a_wan21.log" 2>&1 &
PID_A=$!

# Stagger Worker B to avoid concurrent CPU RAM load spikes while loading 18GB safetensors
sleep 20
run_worker_b > "${OUT_DIR}/worker_b_wan22.log" 2>&1 &
PID_B=$!

FAIL=0
wait "$PID_A" || FAIL=1
wait "$PID_B" || FAIL=1

echo "[NANOLIVE-4GPU] Worker A & B finished (exit=${FAIL}) end=$(date -Is)"
exit "$FAIL"
