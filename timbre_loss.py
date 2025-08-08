"""Timbre loss module for voice cloning fine-tuning."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from loguru import logger


class TimbreLoss(nn.Module):
    """
    Timbre loss for maintaining voice characteristics during fine-tuning.
    
    This loss compares acoustic features between predicted and target audio
    to ensure the model learns to generate audio with similar timbre/voice characteristics.
    """
    
    def __init__(
        self,
        loss_type: str = "l1",
        reduction: str = "mean",
        normalize_features: bool = False,
    ):
        """
        Initialize TimbreLoss.
        
        Args:
            loss_type: Type of loss to use ('l1' or 'l2')
            reduction: Reduction method ('mean', 'sum', or 'none')
            normalize_features: Whether to normalize features before computing loss
        """
        super().__init__()
        self.loss_type = loss_type
        self.reduction = reduction
        self.normalize_features = normalize_features
        
        if loss_type not in ["l1", "l2"]:
            raise ValueError(f"Invalid loss_type: {loss_type}. Must be 'l1' or 'l2'")
        
        if reduction not in ["mean", "sum", "none"]:
            raise ValueError(f"Invalid reduction: {reduction}. Must be 'mean', 'sum', or 'none'")
    
    def forward(
        self,
        predicted_features: torch.Tensor,
        target_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute timbre loss between predicted and target acoustic features.
        
        Args:
            predicted_features: Predicted acoustic features [B, T, D]
            target_features: Target acoustic features [B, T, D]
            mask: Optional mask for valid positions [B, T]
        
        Returns:
            Timbre loss value
        """
        # Ensure same shape
        if predicted_features.shape != target_features.shape:
            min_len = min(predicted_features.shape[1], target_features.shape[1])
            predicted_features = predicted_features[:, :min_len, :]
            target_features = target_features[:, :min_len, :]
            if mask is not None:
                mask = mask[:, :min_len]
        
        # Normalize features if requested
        if self.normalize_features:
            predicted_features = F.normalize(predicted_features, p=2, dim=-1)
            target_features = F.normalize(target_features, p=2, dim=-1)
        
        # Compute loss
        if self.loss_type == "l1":
            loss = F.l1_loss(predicted_features, target_features, reduction='none')
        else:  # l2
            loss = F.mse_loss(predicted_features, target_features, reduction='none')
        
        # Apply mask if provided
        if mask is not None:
            mask = mask.unsqueeze(-1).expand_as(loss)
            loss = loss * mask
            
            if self.reduction == "mean":
                loss = loss.sum() / (mask.sum() + 1e-8)
            elif self.reduction == "sum":
                loss = loss.sum()
        else:
            if self.reduction == "mean":
                loss = loss.mean()
            elif self.reduction == "sum":
                loss = loss.sum()
        
        return loss


class TimbreLossWithCodeExtraction(nn.Module):
    """
    Extended timbre loss that handles code extraction and feature conversion.
    
    This module integrates with HiggsAudioTokenizer to extract acoustic features
    from both predicted codes and target audio.
    """
    
    def __init__(
        self,
        audio_tokenizer,
        loss_type: str = "l1",
        reduction: str = "mean",
        normalize_features: bool = False,
        use_soft_codes: bool = True,
    ):
        """
        Initialize TimbreLossWithCodeExtraction.
        
        Args:
            audio_tokenizer: HiggsAudioTokenizer instance
            loss_type: Type of loss to use ('l1' or 'l2')
            reduction: Reduction method
            normalize_features: Whether to normalize features
            use_soft_codes: Use soft (probabilistic) code extraction instead of hard argmax
        """
        super().__init__()
        self.audio_tokenizer = audio_tokenizer
        self.timbre_loss = TimbreLoss(loss_type, reduction, normalize_features)
        self.use_soft_codes = use_soft_codes
        
        # Freeze tokenizer parameters to save memory
        for param in self.audio_tokenizer.parameters():
            param.requires_grad = False
    
    def extract_acoustic_features_from_codes(
        self,
        codes: torch.Tensor,
        is_soft: bool = False
    ) -> torch.Tensor:
        """
        Extract acoustic features from audio codes using the tokenizer's decoder.
        
        Args:
            codes: Audio codes [B, n_q, T] or soft codes [B, n_q, T, vocab_size]
            is_soft: Whether codes are soft (probabilistic) or hard
        
        Returns:
            Acoustic features [B, T, D]
        """
        with torch.no_grad() if not is_soft else torch.enable_grad():
            if self.audio_tokenizer.quantizer_type == "RVQ":
                # For RVQ, need to decode through quantizer
                if is_soft:
                    # For soft codes, use weighted sum of codebook entries
                    # This maintains differentiability
                    quantized = self.audio_tokenizer.quantizer.decode_soft(codes)
                else:
                    codes = codes.permute(1, 0, 2)  # [n_q, B, T]
                    quantized = self.audio_tokenizer.quantizer.decode(codes)
                quantized = quantized.transpose(1, 2)  # [B, T, D]
            else:
                # For RFSQ
                if is_soft:
                    # Soft decoding for RFSQ
                    codes = codes.permute(0, 2, 1)  # [B, T, n_q]
                    quantized = self.audio_tokenizer.quantizer.get_output_from_soft_indices(codes)
                else:
                    codes = codes.permute(0, 2, 1)  # [B, T, n_q]
                    quantized = self.audio_tokenizer.quantizer.get_output_from_indices(codes)
            
            # Extract acoustic features using fc_post2
            acoustic_features = self.audio_tokenizer.fc_post2(quantized)
            
        return acoustic_features
    
    def extract_acoustic_features_from_audio(
        self,
        audio: torch.Tensor
    ) -> torch.Tensor:
        """
        Extract acoustic features from raw audio using the encoder.
        
        Args:
            audio: Raw audio waveform [B, 1, T] or [B, T]
        
        Returns:
            Acoustic features [B, T', D] where T' is the encoded time dimension
        """
        # Ensure correct shape
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)  # Add channel dimension
        
        with torch.no_grad():
            # Use the DAC encoder to get acoustic features
            acoustic_features = self.audio_tokenizer.encoder(audio)
            # Transpose to [B, T, D] format
            acoustic_features = acoustic_features.transpose(1, 2)
        
        return acoustic_features
    
    def forward(
        self,
        logits: Optional[torch.Tensor] = None,
        predicted_codes: Optional[torch.Tensor] = None,
        target_audio: Optional[torch.Tensor] = None,
        target_features: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute timbre loss.
        
        Args:
            logits: Model output logits [B, T, vocab_size] (if using soft codes)
            predicted_codes: Hard predicted codes [B, n_q, T] (if not using soft codes)
            target_audio: Target audio waveform [B, 1, T_audio]
            target_features: Pre-computed target acoustic features [B, T, D]
            mask: Optional mask for valid positions
            temperature: Temperature for Gumbel-Softmax (if using soft codes)
        
        Returns:
            Tuple of (loss, info_dict) where info_dict contains diagnostic information
        """
        # Get predicted acoustic features
        if self.use_soft_codes and logits is not None:
            # Use Gumbel-Softmax for differentiable code extraction
            # This is a simplified version - actual implementation would need proper reshaping
            soft_codes = F.gumbel_softmax(logits, tau=temperature, hard=False)
            predicted_features = self.extract_acoustic_features_from_codes(
                soft_codes, is_soft=True
            )
        elif predicted_codes is not None:
            predicted_features = self.extract_acoustic_features_from_codes(
                predicted_codes, is_soft=False
            )
        else:
            raise ValueError("Either logits or predicted_codes must be provided")
        
        # Get target acoustic features
        if target_features is None:
            if target_audio is None:
                raise ValueError("Either target_audio or target_features must be provided")
            target_features = self.extract_acoustic_features_from_audio(target_audio)
        
        # Compute loss
        loss = self.timbre_loss(predicted_features, target_features, mask)
        
        # Prepare diagnostic information
        info = {
            "predicted_features_norm": predicted_features.norm(dim=-1).mean().item(),
            "target_features_norm": target_features.norm(dim=-1).mean().item(),
            "features_cosine_sim": F.cosine_similarity(
                predicted_features.mean(dim=1),
                target_features.mean(dim=1),
                dim=-1
            ).mean().item(),
        }
        
        return loss, info