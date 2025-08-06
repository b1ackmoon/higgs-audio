#!/usr/bin/env python
"""Main training script for HiggsAudio LoRA fine-tuning."""

import argparse
import sys
import os
from pathlib import Path
from loguru import logger
import torch
import warnings

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from lora_config import get_default_lora_config, get_pvc_lora_config, LoRAConfig
from lora_trainer import HiggsAudioLoRATrainer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train HiggsAudio with LoRA")
    
    # Model paths
    parser.add_argument(
        "--base_model_path",
        type=str,
        default=None,
        help="Path to base HiggsAudio model"
    )
    parser.add_argument(
        "--audio_tokenizer_path",
        type=str,
        default=None,
        help="Path to audio tokenizer"
    )
    
    # Dataset
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Path to dataset JSON file"
    )
    parser.add_argument(
        "--validation_split",
        type=float,
        default=0.1,
        help="Validation split ratio"
    )
    
    # LoRA hyperparameters
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=32,
        help="LoRA rank"
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=64,
        help="LoRA alpha"
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.1,
        help="LoRA dropout"
    )
    
    # Training hyperparameters
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=10,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=100,
        help="Warmup steps"
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Maximum gradient norm for clipping"
    )
    
    # Output paths
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/root/higgs-audio/pvc_checkpoints",
        help="Output directory for checkpoints"
    )
    parser.add_argument(
        "--final_model_dir",
        type=str,
        default="/root/higgs-audio/pvc_output",
        help="Final model output directory"
    )
    
    # Device and precision
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use"
    )
    parser.add_argument(
        "--mixed_precision",
        action="store_true",
        help="Use mixed precision training"
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Use gradient checkpointing"
    )
    
    # Logging
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=10,
        help="Logging frequency"
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=100,
        help="Checkpoint save frequency"
    )
    parser.add_argument(
        "--eval_steps",
        type=int,
        default=50,
        help="Evaluation frequency"
    )
    
    # Presets
    parser.add_argument(
        "--preset",
        type=str,
        choices=["default", "pvc"],
        default="pvc",
        help="Use preset configuration"
    )
    
    # Actions
    parser.add_argument(
        "--merge_lora",
        action="store_true",
        help="Merge LoRA weights with base model after training"
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Resume training from checkpoint"
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    # Suppress warnings
    warnings.filterwarnings("ignore")
    
    # Setup logging
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    log_file = Path(args.output_dir) / "training.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.add(log_file, level="DEBUG")
    
    # Load configuration
    if args.preset == "pvc":
        config = get_pvc_lora_config()
        logger.info("Using PVC (Personal Voice Clone) preset configuration")
    else:
        config = get_default_lora_config()
        logger.info("Using default configuration")
    
    # Override config with command line arguments
    if args.base_model_path:
        config.base_model_path = args.base_model_path
    if args.audio_tokenizer_path:
        config.audio_tokenizer_path = args.audio_tokenizer_path
    if args.dataset_path:
        config.dataset_path = args.dataset_path
    
    # For PVC preset, only override if explicitly provided different from defaults
    if args.preset != "pvc":
        # For non-preset configs, apply all command line args
        config.validation_split = args.validation_split
        config.lora_rank = args.lora_rank
        config.lora_alpha = args.lora_alpha
        config.lora_dropout = args.lora_dropout
        config.learning_rate = args.learning_rate
        config.num_epochs = args.num_epochs
        config.batch_size = args.batch_size
        config.gradient_accumulation_steps = args.gradient_accumulation_steps
        config.warmup_steps = args.warmup_steps
        config.max_grad_norm = args.max_grad_norm
        config.output_dir = args.output_dir
        config.final_model_dir = args.final_model_dir
        config.device = args.device
        config.mixed_precision = args.mixed_precision
        config.use_gradient_checkpointing = args.gradient_checkpointing
        config.logging_steps = args.logging_steps
        config.save_steps = args.save_steps
        config.eval_steps = args.eval_steps
    else:
        # For PVC preset, only override essential paths and explicitly provided values
        # Keep the preset's optimized values for training parameters
        config.device = args.device
        # Only override num_epochs if explicitly provided
        if args.num_epochs != 10:  # Default value
            config.num_epochs = args.num_epochs
    
    # Check CUDA availability
    if config.device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        config.device = "cpu"
        config.mixed_precision = False
    
    # Log configuration
    logger.info("Training configuration:")
    logger.info(f"  Base model: {config.base_model_path}")
    logger.info(f"  Audio tokenizer: {config.audio_tokenizer_path}")
    logger.info(f"  Dataset: {config.dataset_path}")
    logger.info(f"  LoRA rank: {config.lora_rank}")
    logger.info(f"  LoRA alpha: {config.lora_alpha}")
    logger.info(f"  Learning rate: {config.learning_rate}")
    logger.info(f"  Epochs: {config.num_epochs}")
    logger.info(f"  Batch size: {config.batch_size}")
    logger.info(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
    logger.info(f"  Effective batch size: {config.batch_size * config.gradient_accumulation_steps}")
    logger.info(f"  Device: {config.device}")
    logger.info(f"  Mixed precision: {config.mixed_precision}")
    logger.info(f"  Output directory: {config.output_dir}")
    
    # Initialize trainer
    logger.info("Initializing trainer...")
    trainer = HiggsAudioLoRATrainer(config)
    
    # Load checkpoint if resuming
    if args.resume_from:
        logger.info(f"Resuming from checkpoint: {args.resume_from}")
        # TODO: Implement checkpoint loading
    
    # Start training
    logger.info("Starting training...")
    try:
        trainer.train()
        logger.info("Training completed successfully!")
        
        # Merge LoRA weights if requested
        if args.merge_lora:
            logger.info("Merging LoRA weights with base model...")
            trainer.merge_and_save()
            logger.info("Model merge completed!")
        
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        save_path = Path(config.output_dir) / "interrupted_checkpoint"
        trainer.save_checkpoint(save_path)
        logger.info(f"Saved interrupted checkpoint to {save_path}")
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise


if __name__ == "__main__":
    main()