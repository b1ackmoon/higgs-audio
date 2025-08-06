"""Data loader for HiggsAudio LoRA training."""

import json
import torch
import random
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import librosa
from typing import Dict, List, Optional, Tuple
from loguru import logger
from transformers import AutoTokenizer

from boson_multimodal.data_types import Message, ChatMLSample, AudioContent, TextContent
from boson_multimodal.dataset.chatml_dataset import (
    ChatMLDatasetSample,
    prepare_chatml_sample,
)
from boson_multimodal.data_collator.higgs_audio_collator import HiggsAudioSampleCollator


class HiggsAudioDataset(Dataset):
    """Dataset for HiggsAudio LoRA training."""
    
    def __init__(
        self,
        dataset_path: str,
        tokenizer,
        audio_tokenizer,
        mode: str = "train",
        validation_split: float = 0.1,
        max_length: int = 2048,
        seed: int = 42,
    ):
        """Initialize dataset.
        
        Args:
            dataset_path: Path to dataset JSON file
            tokenizer: Text tokenizer
            audio_tokenizer: Audio tokenizer
            mode: "train" or "val"
            validation_split: Fraction of data for validation
            max_length: Maximum sequence length
            seed: Random seed for splitting
        """
        self.tokenizer = tokenizer
        self.audio_tokenizer = audio_tokenizer
        self.max_length = max_length
        
        # Load dataset
        with open(dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        self.samples = data["data"]
        
        # Split into train/val
        random.seed(seed)
        random.shuffle(self.samples)
        
        split_idx = int(len(self.samples) * (1 - validation_split))
        if mode == "train":
            self.samples = self.samples[:split_idx]
        else:
            self.samples = self.samples[split_idx:]
        
        logger.info(f"Loaded {len(self.samples)} {mode} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """Get a single sample."""
        sample = self.samples[idx]
        
        # Load audio and encode
        audio_path = sample["audio_path"]
        text = sample["text"]
        speaker = sample.get("speaker", "default")
        
        # Encode audio
        try:
            audio_tokens = self.audio_tokenizer.encode(audio_path)
            # Ensure audio_tokens is on CPU to avoid device mismatch
            if audio_tokens is not None and hasattr(audio_tokens, 'cpu'):
                audio_tokens = audio_tokens.cpu()
        except Exception as e:
            logger.warning(f"Failed to encode audio {audio_path}: {e}")
            # Return None to skip this sample
            return None
        
        # Create ChatML format messages
        system_message = Message(
            role="system",
            content="Generate audio following instruction.",
        )
        
        user_message = Message(
            role="user",
            content=text,
        )
        
        assistant_message = Message(
            role="assistant",
            content=AudioContent(audio_url=audio_path),
        )
        
        messages = [system_message, user_message, assistant_message]
        chatml_sample = ChatMLSample(messages=messages)
        
        # Prepare tokens
        input_tokens, label_tokens, _, _ = prepare_chatml_sample(
            chatml_sample, 
            self.tokenizer
        )
        
        # Add assistant header
        assistant_header = self.tokenizer.encode(
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
            add_special_tokens=False
        )
        input_tokens.extend(assistant_header)
        
        # Sync label_tokens length with input_tokens
        if label_tokens is not None:
            # For assistant header part, set to -100 (no loss calculation)
            label_tokens.extend([-100] * len(assistant_header))
        else:
            # If prepare_chatml_sample returns None, create all -100 labels
            label_tokens = [-100] * len(input_tokens)
        
        # Create dataset sample
        dataset_sample = ChatMLDatasetSample(
            input_ids=torch.LongTensor(input_tokens),
            label_ids=torch.LongTensor(label_tokens),
            audio_ids_concat=audio_tokens if audio_tokens is not None else None,
            audio_ids_start=torch.tensor([0, audio_tokens.shape[1]]) if audio_tokens is not None else None,
            audio_waveforms_concat=None,
            audio_waveforms_start=None,
            audio_sample_rate=None,
            audio_speaker_indices=None,
        )
        
        return dataset_sample


def create_data_loader(
    dataset_path: str,
    tokenizer,
    audio_tokenizer,
    collator,
    batch_size: int = 1,
    mode: str = "train",
    validation_split: float = 0.1,
    num_workers: int = 0,
) -> DataLoader:
    """Create data loader for training or validation.
    
    Args:
        dataset_path: Path to dataset JSON
        tokenizer: Text tokenizer
        audio_tokenizer: Audio tokenizer
        collator: Data collator
        batch_size: Batch size
        mode: "train" or "val"
        validation_split: Validation split ratio
        num_workers: Number of data loading workers
    
    Returns:
        DataLoader instance
    """
    dataset = HiggsAudioDataset(
        dataset_path=dataset_path,
        tokenizer=tokenizer,
        audio_tokenizer=audio_tokenizer,
        mode=mode,
        validation_split=validation_split,
    )
    
    # Custom collate function to handle None samples
    def collate_fn(batch):
        # Filter out None samples
        batch = [sample for sample in batch if sample is not None]
        if len(batch) == 0:
            return None
        return collator(batch)
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(mode == "train"),
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    
    return loader