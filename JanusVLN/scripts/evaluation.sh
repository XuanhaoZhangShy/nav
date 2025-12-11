export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
MASTER_PORT=$((RANDOM % 101 + 20000))

CHECKPOINT="JanusVLN_Extra"
echo "CHECKPOINT: ${CHECKPOINT}"
OUTPUT_PATH="evaluation"
echo "OUTPUT_PATH: ${OUTPUT_PATH}"
CONFIG="config/vln_r2r.yaml"
echo "CONFIG: ${CONFIG}"

# Pin GPUs here; default uses GPU 0,1,2,3
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

# Allow overriding GPU count; fall back to visible CUDA device count
NPROC_PER_NODE=${NPROC_PER_NODE:-$(python - <<'PY'
import torch
try:
    print(torch.cuda.device_count())
except Exception:
    print(0)
PY
)}

if [ "$NPROC_PER_NODE" -lt 1 ]; then
  echo "No CUDA devices detected or invalid NPROC_PER_NODE=${NPROC_PER_NODE}. Please set NPROC_PER_NODE to available GPU count."
  exit 1
fi

echo "NPROC_PER_NODE: ${NPROC_PER_NODE}"

torchrun --nproc_per_node=${NPROC_PER_NODE} --master_port=$MASTER_PORT src/evaluation.py --model_path $CHECKPOINT --habitat_config_path $CONFIG --save_video --output_path $OUTPUT_PATH
