#!/bin/bash
# Optimized training script for memory-constrained environments

echo "============================================"
echo "HiggsAudio LoRA Training (Optimized)"
echo "============================================"

# Activate conda environment
source activate ./conda_env

# Set CUDA memory optimization
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Training settings optimized for memory
PRESET="pvc"
BATCH_SIZE=1
GRAD_ACCUM=8  # Higher accumulation to simulate larger batch
EPOCHS=50
LEARNING_RATE=2e-5  # Lower learning rate
LORA_RANK=16  # Reduced rank to save memory
LORA_ALPHA=32

echo ""
echo "Optimized Configuration:"
echo "  Preset: $PRESET"
echo "  Batch size: $BATCH_SIZE"
echo "  Gradient accumulation: $GRAD_ACCUM"
echo "  Effective batch size: $((BATCH_SIZE * GRAD_ACCUM))"
echo "  Epochs: $EPOCHS"
echo "  Learning rate: $LEARNING_RATE"
echo "  LoRA rank: $LORA_RANK (reduced for memory)"
echo "  Mixed precision: ON"
echo "  Gradient checkpointing: ON"
echo ""

# Create output directories
mkdir -p pvc_checkpoints
mkdir -p pvc_output

# Clear GPU memory cache
python -c "import torch; torch.cuda.empty_cache()"

# Start training with optimizations
echo "Starting optimized training..."
python train_lora.py \
    --preset $PRESET \
    --batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --num_epochs $EPOCHS \
    --learning_rate $LEARNING_RATE \
    --lora_rank $LORA_RANK \
    --lora_alpha $LORA_ALPHA \
    --mixed_precision \
    --gradient_checkpointing \
    --logging_steps 5 \
    --save_steps 50 \
    --eval_steps 25

echo ""
echo "Training complete!"
echo "Checkpoints saved in: pvc_checkpoints/"
echo "Final model saved in: pvc_output/"
