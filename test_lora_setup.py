#!/usr/bin/env python
"""Test script to verify LoRA setup and basic functionality."""

import sys
import os
from pathlib import Path
import torch
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def test_imports():
    """Test if all required modules can be imported."""
    logger.info("Testing imports...")
    
    try:
        import peft
        logger.success("✓ peft imported successfully")
    except ImportError as e:
        logger.error(f"✗ Failed to import peft: {e}")
        return False
    
    try:
        from lora_config import get_pvc_lora_config
        logger.success("✓ lora_config imported successfully")
    except ImportError as e:
        logger.error(f"✗ Failed to import lora_config: {e}")
        return False
    
    try:
        from data_loader import HiggsAudioDataset
        logger.success("✓ data_loader imported successfully")
    except ImportError as e:
        logger.error(f"✗ Failed to import data_loader: {e}")
        return False
    
    try:
        from lora_trainer import HiggsAudioLoRATrainer
        logger.success("✓ lora_trainer imported successfully")
    except ImportError as e:
        logger.error(f"✗ Failed to import lora_trainer: {e}")
        return False
    
    return True


def test_config():
    """Test configuration loading."""
    logger.info("Testing configuration...")
    
    try:
        from lora_config import get_pvc_lora_config
        config = get_pvc_lora_config()
        
        logger.info(f"  LoRA rank: {config.lora_rank}")
        logger.info(f"  LoRA alpha: {config.lora_alpha}")
        logger.info(f"  Learning rate: {config.learning_rate}")
        logger.info(f"  Target modules: {config.target_modules}")
        
        logger.success("✓ Configuration loaded successfully")
        return True
    except Exception as e:
        logger.error(f"✗ Failed to load configuration: {e}")
        return False


def test_dataset():
    """Test dataset loading."""
    logger.info("Testing dataset...")
    
    dataset_path = Path("/root/higgs-audio/dataset.json")
    
    if not dataset_path.exists():
        logger.warning(f"Dataset file not found at {dataset_path}")
        return False
    
    try:
        import json
        with open(dataset_path, "r") as f:
            data = json.load(f)
        
        num_samples = len(data.get("data", []))
        logger.info(f"  Found {num_samples} samples in dataset")
        
        if num_samples > 0:
            sample = data["data"][0]
            logger.info(f"  Sample keys: {list(sample.keys())}")
            logger.info(f"  Sample text: {sample.get('text', '')[:50]}...")
        
        logger.success("✓ Dataset loaded successfully")
        return True
    except Exception as e:
        logger.error(f"✗ Failed to load dataset: {e}")
        return False


def test_model_paths():
    """Test if model paths exist."""
    logger.info("Testing model paths...")
    
    from lora_config import get_pvc_lora_config
    config = get_pvc_lora_config()
    
    base_model_path = Path(config.base_model_path)
    tokenizer_path = Path(config.audio_tokenizer_path)
    
    paths_exist = True
    
    if base_model_path.exists():
        logger.success(f"✓ Base model path exists: {base_model_path}")
    else:
        logger.warning(f"✗ Base model path not found: {base_model_path}")
        paths_exist = False
    
    if tokenizer_path.exists():
        logger.success(f"✓ Tokenizer path exists: {tokenizer_path}")
    else:
        logger.warning(f"✗ Tokenizer path not found: {tokenizer_path}")
        paths_exist = False
    
    return paths_exist


def test_device():
    """Test device availability."""
    logger.info("Testing device...")
    
    if torch.cuda.is_available():
        logger.success(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        logger.info(f"  CUDA version: {torch.version.cuda}")
        logger.info(f"  Available memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        logger.warning("✗ CUDA not available, will use CPU")
    
    return True


def test_lora_application():
    """Test if LoRA can be applied to a dummy model."""
    logger.info("Testing LoRA application...")
    
    try:
        from peft import LoraConfig, get_peft_model, TaskType
        import torch.nn as nn
        
        # Create a simple dummy model
        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(128, 128)
                self.v_proj = nn.Linear(128, 128)
                self.k_proj = nn.Linear(128, 128)
                self.o_proj = nn.Linear(128, 128)
            
            def forward(self, x):
                return self.o_proj(self.q_proj(x))
        
        model = DummyModel()
        
        # Apply LoRA
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.1,
        )
        
        peft_model = get_peft_model(model, lora_config)
        
        # Check trainable parameters
        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in peft_model.parameters())
        
        logger.info(f"  Trainable params: {trainable_params:,}")
        logger.info(f"  Total params: {total_params:,}")
        logger.info(f"  Trainable %: {100 * trainable_params / total_params:.2f}%")
        
        logger.success("✓ LoRA application successful")
        return True
    except Exception as e:
        logger.error(f"✗ Failed to apply LoRA: {e}")
        return False


def main():
    """Run all tests."""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    
    logger.info("=" * 60)
    logger.info("HiggsAudio LoRA Setup Test")
    logger.info("=" * 60)
    
    tests = [
        ("Imports", test_imports),
        ("Configuration", test_config),
        ("Dataset", test_dataset),
        ("Model Paths", test_model_paths),
        ("Device", test_device),
        ("LoRA Application", test_lora_application),
    ]
    
    results = []
    for test_name, test_func in tests:
        logger.info("")
        result = test_func()
        results.append((test_name, result))
    
    # Summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("Test Summary")
    logger.info("=" * 60)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"{test_name:20} {status}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        logger.success("\n🎉 All tests passed! Ready for training.")
        logger.info("\nTo start training, run:")
        logger.info("  python train_lora.py --preset pvc")
    else:
        logger.warning("\n⚠️ Some tests failed. Please check the issues above.")
        logger.info("\nCommon fixes:")
        logger.info("  1. Install missing dependencies: pip install peft")
        logger.info("  2. Check model paths in lora_config.py")
        logger.info("  3. Ensure dataset.json exists and is properly formatted")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())