#!/usr/bin/env python
"""Test script for timbre loss functionality."""

import sys
import torch
from pathlib import Path
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from boson_multimodal.audio_processing.higgs_audio_tokenizer import load_higgs_audio_tokenizer
from timbre_loss import TimbreLoss, TimbreLossWithCodeExtraction
from acoustic_feature_extractor import AcousticFeatureExtractor
from lora_config import get_pvc_lora_config


def test_basic_timbre_loss():
    """Test basic timbre loss computation."""
    logger.info("Testing basic timbre loss...")
    
    # Create random features
    batch_size, seq_len, feature_dim = 2, 100, 128
    predicted = torch.randn(batch_size, seq_len, feature_dim)
    target = torch.randn(batch_size, seq_len, feature_dim)
    
    # Test L1 loss
    loss_fn = TimbreLoss(loss_type="l1")
    loss = loss_fn(predicted, target)
    logger.info(f"L1 loss: {loss.item():.4f}")
    assert loss.item() > 0, "Loss should be positive"
    
    # Test L2 loss
    loss_fn = TimbreLoss(loss_type="l2")
    loss = loss_fn(predicted, target)
    logger.info(f"L2 loss: {loss.item():.4f}")
    assert loss.item() > 0, "Loss should be positive"
    
    # Test with mask
    mask = torch.ones(batch_size, seq_len)
    mask[:, seq_len//2:] = 0  # Mask out second half
    loss_fn = TimbreLoss(loss_type="l1")
    loss_masked = loss_fn(predicted, target, mask)
    logger.info(f"Masked L1 loss: {loss_masked.item():.4f}")
    
    # Test normalized features
    loss_fn = TimbreLoss(loss_type="l1", normalize_features=True)
    loss_norm = loss_fn(predicted, target)
    logger.info(f"Normalized L1 loss: {loss_norm.item():.4f}")
    
    logger.info("✓ Basic timbre loss tests passed")


def test_acoustic_feature_extraction():
    """Test acoustic feature extraction."""
    logger.info("Testing acoustic feature extraction...")
    
    # Load configuration
    config = get_pvc_lora_config()
    
    # Check if tokenizer exists
    tokenizer_path = config.audio_tokenizer_path
    if not Path(tokenizer_path).exists():
        logger.warning(f"Audio tokenizer not found at {tokenizer_path}")
        logger.warning("Skipping acoustic feature extraction test")
        return
    
    try:
        # Load tokenizer
        logger.info(f"Loading audio tokenizer from {tokenizer_path}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        audio_tokenizer = load_higgs_audio_tokenizer(tokenizer_path, device=device)
        
        # Create feature extractor
        extractor = AcousticFeatureExtractor(
            audio_tokenizer=audio_tokenizer,
            device=device
        )
        
        # Test with random audio
        sample_rate = 16000
        duration = 2  # seconds
        waveform = torch.randn(1, 1, sample_rate * duration)
        
        logger.info("Extracting features from random waveform...")
        features = extractor.extract_from_waveform(waveform, sample_rate)
        logger.info(f"Extracted features shape: {features.shape}")
        
        # Test with codes
        n_q = audio_tokenizer.n_q
        seq_len = 50
        codes = torch.randint(0, 1024, (1, n_q, seq_len))
        
        logger.info("Extracting features from codes...")
        features_from_codes = extractor.extract_from_codes(codes, code_type="hard")
        logger.info(f"Features from codes shape: {features_from_codes.shape}")
        
        logger.info("✓ Acoustic feature extraction tests passed")
        
    except Exception as e:
        logger.error(f"Failed to test acoustic feature extraction: {e}")
        raise


def test_timbre_loss_with_tokenizer():
    """Test timbre loss with actual tokenizer."""
    logger.info("Testing timbre loss with tokenizer...")
    
    # Load configuration
    config = get_pvc_lora_config()
    
    # Check if tokenizer exists
    tokenizer_path = config.audio_tokenizer_path
    if not Path(tokenizer_path).exists():
        logger.warning(f"Audio tokenizer not found at {tokenizer_path}")
        logger.warning("Skipping timbre loss with tokenizer test")
        return
    
    try:
        # Load tokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        audio_tokenizer = load_higgs_audio_tokenizer(tokenizer_path, device=device)
        
        # Create timbre loss module
        timbre_loss_module = TimbreLossWithCodeExtraction(
            audio_tokenizer=audio_tokenizer,
            loss_type="l1",
            use_soft_codes=False,  # Use hard codes for testing
        )
        
        # Test with random inputs
        batch_size = 2
        n_q = audio_tokenizer.n_q
        seq_len = 50
        
        # Random predicted codes
        predicted_codes = torch.randint(0, 1024, (batch_size, n_q, seq_len))
        
        # Random target audio
        audio_len = 16000 * 2  # 2 seconds
        target_audio = torch.randn(batch_size, 1, audio_len)
        
        logger.info("Computing timbre loss...")
        loss, info = timbre_loss_module(
            predicted_codes=predicted_codes,
            target_audio=target_audio,
        )
        
        logger.info(f"Timbre loss: {loss.item():.4f}")
        logger.info(f"Loss info: {info}")
        
        assert loss.item() >= 0, "Loss should be non-negative"
        
        logger.info("✓ Timbre loss with tokenizer tests passed")
        
    except Exception as e:
        logger.error(f"Failed to test timbre loss with tokenizer: {e}")
        raise


def main():
    """Run all tests."""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    
    logger.info("=" * 50)
    logger.info("Starting timbre loss tests")
    logger.info("=" * 50)
    
    # Run tests
    test_basic_timbre_loss()
    logger.info("")
    
    test_acoustic_feature_extraction()
    logger.info("")
    
    test_timbre_loss_with_tokenizer()
    logger.info("")
    
    logger.info("=" * 50)
    logger.info("All tests completed successfully!")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()