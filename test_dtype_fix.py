#!/usr/bin/env python
"""Test script to verify dtype fix works."""

import torch
import sys
from pathlib import Path
from loguru import logger

# Test the dtype conversion logic
def test_dtype_conversion():
    """Test that our dtype conversion works correctly."""
    logger.info("Testing dtype conversion...")
    
    # Simulate the scenario
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create tensors with different dtypes (simulating our problem)
    final_embedding = torch.zeros((2, 10, 768), dtype=torch.bfloat16, device=device)
    audio_embed = torch.randn((5, 768), dtype=torch.float32, device=device)
    
    logger.info(f"final_embedding dtype: {final_embedding.dtype}")
    logger.info(f"audio_embed dtype: {audio_embed.dtype}")
    
    # Test our fix
    try:
        # This would fail without .to()
        # final_embedding[0, 0:5] = audio_embed  # Would cause error
        
        # This should work with our fix
        final_embedding[0, 0:5] = audio_embed.to(final_embedding.dtype)
        logger.success("✓ Dtype conversion works!")
        return True
    except Exception as e:
        logger.error(f"✗ Dtype conversion failed: {e}")
        return False


def quick_training_test():
    """Quick test to see if training can start."""
    logger.info("\nTesting if training can start...")
    
    import os
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # Import our modules
    sys.path.insert(0, str(Path(__file__).parent))
    
    try:
        from lora_config import LoRAConfig
        from lora_trainer import HiggsAudioLoRATrainer
        
        # Create minimal config for testing
        config = LoRAConfig()
        config.num_epochs = 1
        config.logging_steps = 1
        config.save_steps = 100
        config.eval_steps = 100
        config.lora_rank = 8  # Very small for testing
        config.lora_alpha = 16
        config.mixed_precision = True  # This triggers the dtype issue
        
        logger.info("Initializing trainer with mixed precision...")
        trainer = HiggsAudioLoRATrainer(config)
        
        logger.success("✓ Trainer initialized successfully!")
        
        # Try one training step
        logger.info("Attempting one training step...")
        trainer.model.train()
        
        # Get one batch
        for batch in trainer.train_loader:
            if batch is None:
                continue
            
            from dataclasses import asdict
            batch_dict = asdict(batch)
            
            # Move to device
            for k, v in batch_dict.items():
                if isinstance(v, torch.Tensor):
                    batch_dict[k] = v.to(trainer.device)
            
            # Try forward pass
            logger.info("Running forward pass...")
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                outputs = trainer.model(**batch_dict)
            
            logger.success("✓ Forward pass successful!")
            logger.info(f"Loss: {outputs.loss.item():.4f}")
            return True
            
    except Exception as e:
        logger.error(f"✗ Training test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    
    success = True
    
    # Test 1: Basic dtype conversion
    if not test_dtype_conversion():
        success = False
    
    # Test 2: Quick training test
    if not quick_training_test():
        success = False
    
    if success:
        logger.success("\n🎉 All tests passed! The dtype fix works correctly.")
    else:
        logger.error("\n❌ Some tests failed. Please check the errors above.")
    
    sys.exit(0 if success else 1)