#!/bin/bash
# Quick start script for HiggsAudio LoRA training

echo "============================================"
echo "HiggsAudio LoRA Training Script"
echo "============================================"

# Activate conda environment
source activate ./conda_env

# Default settings for PVC training
PRESET="pvc"
BATCH_SIZE=1
GRAD_ACCUM=4
EPOCHS=5  # Start with fewer epochs for testing
LEARNING_RATE=5e-5

echo ""
echo "Training Configuration:"
echo "  Preset: $PRESET"
echo "  Batch size: $BATCH_SIZE"
echo "  Gradient accumulation: $GRAD_ACCUM"
echo "  Effective batch size: $((BATCH_SIZE * GRAD_ACCUM))"
echo "  Epochs: $EPOCHS"
echo "  Learning rate: $LEARNING_RATE"
echo ""

# Create output directories
mkdir -p pvc_checkpoints
mkdir -p pvc_output

# Start training
echo "Starting training..."
python train_lora.py \
    --preset $PRESET \
    --batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --num_epochs $EPOCHS \
    --learning_rate $LEARNING_RATE \
    --mixed_precision \
    --gradient_checkpointing \
    --logging_steps 5 \
    --save_steps 50 \
    --eval_steps 25

echo ""
echo "Training complete!"
echo "Checkpoints saved in: pvc_checkpoints/"
echo "Final model saved in: pvc_output/"