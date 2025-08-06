#!/usr/bin/env python
"""Test script to verify data loader fix."""

import sys
import torch
from pathlib import Path
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from transformers import AutoTokenizer, AutoConfig
from boson_multimodal.audio_processing.higgs_audio_tokenizer import load_higgs_audio_tokenizer
from boson_multimodal.data_collator.higgs_audio_collator import HiggsAudioSampleCollator
from data_loader import HiggsAudioDataset
from dataclasses import asdict


def test_data_loader():
    """Test data loader with fixed label_ids."""
    logger.info("Testing data loader...")
    
    # Load tokenizers
    model_path = "/root/autodl-tmp/Pretrained_Models/bosonai/higgs-audio-v2-generation-3B-base"
    tokenizer_path = "/root/autodl-tmp/Pretrained_Models/bosonai/higgs-audio-v2-tokenizer"
    
    logger.info("Loading tokenizers...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    config = AutoConfig.from_pretrained(model_path)
    audio_tokenizer = load_higgs_audio_tokenizer(tokenizer_path, device="cpu")
    
    # Create dataset
    logger.info("Creating dataset...")
    dataset = HiggsAudioDataset(
        dataset_path="/root/higgs-audio/dataset.json",
        tokenizer=tokenizer,
        audio_tokenizer=audio_tokenizer,
        mode="train",
        validation_split=0.1,
    )
    
    # Get a sample
    logger.info("Getting a sample...")
    sample = dataset[0]
    
    if sample is None:
        logger.error("Failed to get sample")
        return False
    
    # Check lengths
    input_len = len(sample.input_ids)
    label_len = len(sample.label_ids) if sample.label_ids is not None else 0
    
    logger.info(f"Input IDs length: {input_len}")
    logger.info(f"Label IDs length: {label_len}")
    
    if sample.label_ids is not None and input_len != label_len:
        logger.error(f"Length mismatch! Input: {input_len}, Label: {label_len}")
        return False
    
    # Test with collator
    logger.info("Testing with collator...")
    collator = HiggsAudioSampleCollator(
        whisper_processor=None,
        audio_in_token_id=config.audio_in_token_idx,
        audio_out_token_id=config.audio_out_token_idx,
        audio_stream_bos_id=config.audio_stream_bos_id,
        audio_stream_eos_id=config.audio_stream_eos_id,
        encode_whisper_embed=config.encode_whisper_embed,
        pad_token_id=config.pad_token_id,
        return_audio_in_tokens=config.encode_audio_in_tokens,
        use_delay_pattern=config.use_delay_pattern,
        round_to=1,
        audio_num_codebooks=config.audio_num_codebooks,
    )
    
    try:
        batch = collator([sample])
        logger.success("✓ Collator processed successfully!")
        
        # Print batch info
        batch_dict = asdict(batch)
        for key, value in batch_dict.items():
            if value is not None and hasattr(value, 'shape'):
                logger.info(f"  {key}: shape {value.shape}")
        
        return True
    except Exception as e:
        logger.error(f"✗ Collator failed: {e}")
        return False


if __name__ == "__main__":
    success = test_data_loader()
    if success:
        logger.success("\n🎉 Data loader test passed! Ready for training.")
    else:
        logger.error("\n❌ Data loader test failed. Please check the error above.")
    sys.exit(0 if success else 1)