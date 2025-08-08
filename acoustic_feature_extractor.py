"""Acoustic feature extraction utilities for timbre loss computation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union, List
import numpy as np
from pathlib import Path
import librosa
import pickle
from loguru import logger
from tqdm import tqdm


class AcousticFeatureExtractor:
    """
    Utility class for extracting and caching acoustic features from audio.
    
    This class provides methods to:
    - Extract acoustic features from raw audio using HiggsAudioTokenizer
    - Cache extracted features for efficient training
    - Batch process audio files
    """
    
    def __init__(
        self,
        audio_tokenizer,
        cache_dir: Optional[str] = None,
        device: str = "cuda",
    ):
        """
        Initialize the acoustic feature extractor.
        
        Args:
            audio_tokenizer: HiggsAudioTokenizer instance
            cache_dir: Directory to cache extracted features
            device: Device to use for computation
        """
        self.audio_tokenizer = audio_tokenizer
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Move tokenizer to device
        self.audio_tokenizer = self.audio_tokenizer.to(self.device)
        
        # Freeze tokenizer parameters
        for param in self.audio_tokenizer.parameters():
            param.requires_grad = False
    
    def extract_from_audio_file(
        self,
        audio_path: str,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        Extract acoustic features from an audio file.
        
        Args:
            audio_path: Path to audio file
            use_cache: Whether to use cached features if available
        
        Returns:
            Acoustic features tensor [T, D]
        """
        audio_path = Path(audio_path)
        
        # Check cache
        if use_cache and self.cache_dir:
            cache_file = self.cache_dir / f"{audio_path.stem}_acoustic.pt"
            if cache_file.exists():
                logger.debug(f"Loading cached features from {cache_file}")
                return torch.load(cache_file, map_location=self.device)
        
        # Load audio
        audio, sr = librosa.load(str(audio_path), sr=self.audio_tokenizer.sample_rate, mono=True)
        
        # Extract features
        features = self.extract_from_waveform(audio, sr)
        
        # Save to cache
        if use_cache and self.cache_dir:
            cache_file = self.cache_dir / f"{audio_path.stem}_acoustic.pt"
            torch.save(features.cpu(), cache_file)
            logger.debug(f"Saved features to {cache_file}")
        
        return features
    
    def extract_from_waveform(
        self,
        waveform: Union[np.ndarray, torch.Tensor],
        sample_rate: int = None,
    ) -> torch.Tensor:
        """
        Extract acoustic features from audio waveform.
        
        Args:
            waveform: Audio waveform [T] or [1, T]
            sample_rate: Sample rate of the audio
        
        Returns:
            Acoustic features tensor [T', D]
        """
        # Convert to tensor if needed
        if isinstance(waveform, np.ndarray):
            waveform = torch.from_numpy(waveform).float()
        
        # Ensure correct shape
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0).unsqueeze(0)  # [1, 1, T]
        elif waveform.dim() == 2:
            waveform = waveform.unsqueeze(0)  # [1, C, T]
        
        # Move to device
        waveform = waveform.to(self.device)
        
        # Resample if needed
        if sample_rate and sample_rate != self.audio_tokenizer.sample_rate:
            import torchaudio
            waveform = torchaudio.functional.resample(
                waveform,
                sample_rate,
                self.audio_tokenizer.sample_rate
            )
        
        with torch.no_grad():
            # Extract acoustic features using DAC encoder
            acoustic_features = self.audio_tokenizer.encoder(waveform)
            # Transpose to [B, T, D] format
            acoustic_features = acoustic_features.transpose(1, 2)
        
        # Return without batch dimension
        return acoustic_features.squeeze(0)
    
    def extract_from_codes(
        self,
        codes: torch.Tensor,
        code_type: str = "hard",
    ) -> torch.Tensor:
        """
        Extract acoustic features from audio codes.
        
        Args:
            codes: Audio codes [B, n_q, T] or soft codes [B, n_q, T, vocab_size]
            code_type: "hard" for discrete codes, "soft" for probabilistic codes
        
        Returns:
            Acoustic features [B, T, D]
        """
        codes = codes.to(self.device)
        
        with torch.no_grad() if code_type == "hard" else torch.enable_grad():
            if self.audio_tokenizer.quantizer_type == "RVQ":
                if code_type == "soft":
                    # For soft codes, need custom implementation
                    # This is a placeholder - actual implementation would need
                    # access to quantizer codebooks
                    raise NotImplementedError("Soft code extraction for RVQ not yet implemented")
                else:
                    codes = codes.permute(1, 0, 2)  # [n_q, B, T]
                    quantized = self.audio_tokenizer.quantizer.decode(codes)
                quantized = quantized.transpose(1, 2)  # [B, T, D]
            else:  # RFSQ
                codes = codes.permute(0, 2, 1)  # [B, T, n_q]
                if code_type == "soft":
                    # For soft codes with RFSQ
                    raise NotImplementedError("Soft code extraction for RFSQ not yet implemented")
                else:
                    quantized = self.audio_tokenizer.quantizer.get_output_from_indices(codes)
            
            # Extract acoustic features using fc_post2
            acoustic_features = self.audio_tokenizer.fc_post2(quantized)
        
        return acoustic_features
    
    def batch_extract_from_files(
        self,
        audio_paths: List[str],
        batch_size: int = 8,
        use_cache: bool = True,
        show_progress: bool = True,
    ) -> List[torch.Tensor]:
        """
        Extract features from multiple audio files in batches.
        
        Args:
            audio_paths: List of audio file paths
            batch_size: Batch size for processing
            use_cache: Whether to use cached features
            show_progress: Whether to show progress bar
        
        Returns:
            List of acoustic feature tensors
        """
        features_list = []
        
        iterator = tqdm(audio_paths, desc="Extracting features") if show_progress else audio_paths
        
        for audio_path in iterator:
            features = self.extract_from_audio_file(audio_path, use_cache=use_cache)
            features_list.append(features)
        
        return features_list
    
    def precompute_dataset_features(
        self,
        dataset_path: str,
        output_dir: str,
        batch_size: int = 8,
    ):
        """
        Precompute and save acoustic features for an entire dataset.
        
        Args:
            dataset_path: Path to dataset JSON file
            output_dir: Directory to save precomputed features
            batch_size: Batch size for processing
        """
        import json
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load dataset
        with open(dataset_path, 'r') as f:
            dataset = json.load(f)
        
        logger.info(f"Precomputing features for {len(dataset)} samples")
        
        # Process each sample
        for idx, sample in enumerate(tqdm(dataset, desc="Precomputing features")):
            if 'audio' not in sample:
                continue
            
            audio_path = sample['audio']
            output_file = output_dir / f"sample_{idx}_acoustic.pt"
            
            # Skip if already computed
            if output_file.exists():
                continue
            
            try:
                # Extract features
                features = self.extract_from_audio_file(audio_path, use_cache=False)
                
                # Save features
                torch.save({
                    'features': features.cpu(),
                    'audio_path': audio_path,
                    'sample_idx': idx,
                }, output_file)
                
            except Exception as e:
                logger.error(f"Failed to process {audio_path}: {e}")
                continue
        
        logger.info(f"Features saved to {output_dir}")


class AcousticFeatureCache:
    """
    In-memory cache for acoustic features during training.
    
    This class maintains a dictionary of precomputed features
    to avoid repeated computation during training.
    """
    
    def __init__(self, max_size: int = 1000):
        """
        Initialize the feature cache.
        
        Args:
            max_size: Maximum number of features to cache
        """
        self.cache = {}
        self.max_size = max_size
        self.access_count = {}
    
    def get(self, key: str) -> Optional[torch.Tensor]:
        """Get features from cache."""
        if key in self.cache:
            self.access_count[key] = self.access_count.get(key, 0) + 1
            return self.cache[key]
        return None
    
    def put(self, key: str, features: torch.Tensor):
        """Add features to cache."""
        # Check cache size
        if len(self.cache) >= self.max_size:
            # Remove least accessed item
            if self.access_count:
                min_key = min(self.access_count, key=self.access_count.get)
                del self.cache[min_key]
                del self.access_count[min_key]
        
        self.cache[key] = features
        self.access_count[key] = 1
    
    def clear(self):
        """Clear the cache."""
        self.cache.clear()
        self.access_count.clear()
    
    def __len__(self):
        """Get cache size."""
        return len(self.cache)
    
    def __contains__(self, key):
        """Check if key is in cache."""
        return key in self.cache