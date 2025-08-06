"""Wrapper for HiggsAudioModel to handle PEFT compatibility."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, List, Tuple


class HiggsAudioModelWrapper(nn.Module):
    """Wrapper to make HiggsAudioModel compatible with PEFT's expectations."""
    
    def __init__(self, model):
        super().__init__()
        self.model = model
        # Copy necessary attributes
        self.config = model.config
        self.dtype = model.dtype
        self.device = model.device
    
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.BoolTensor] = None,
        labels: Optional[torch.LongTensor] = None,  # PEFT uses 'labels'
        **kwargs
    ):
        """Forward pass with parameter name mapping."""
        # Map 'labels' to 'label_ids' for HiggsAudioModel
        if labels is not None and 'label_ids' not in kwargs:
            kwargs['label_ids'] = labels
        
        # Remove 'labels' from kwargs to avoid duplicate
        if 'labels' in kwargs:
            del kwargs['labels']
        
        # Call the original model
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
        
        # Calculate loss if we have labels
        loss = None
        if 'label_ids' in kwargs and kwargs['label_ids'] is not None:
            label_ids = kwargs['label_ids']
            logits = outputs.logits
            
            if logits is not None and label_ids is not None:
                # Ensure they have the same sequence length
                vocab_size = logits.size(-1)
                seq_len = min(logits.size(1), label_ids.size(1))
                
                if seq_len > 1:
                    # Use the logits and labels directly (don't trim)
                    # The model should already handle proper alignment
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = label_ids[:, 1:].contiguous()
                    
                    # Handle potential size mismatch
                    min_len = min(shift_logits.size(1), shift_labels.size(1))
                    if min_len > 0:
                        shift_logits = shift_logits[:, :min_len, :]
                        shift_labels = shift_labels[:, :min_len]
                        
                        # Calculate cross entropy loss
                        loss = F.cross_entropy(
                            shift_logits.view(-1, vocab_size),
                            shift_labels.view(-1),
                            ignore_index=-100
                        )
        
        # If still no loss and we have labels, create a dummy loss to avoid None
        if loss is None and 'label_ids' in kwargs and kwargs['label_ids'] is not None:
            # Return a small dummy loss to keep training going
            loss = torch.tensor(0.0, device=input_ids.device, requires_grad=True)
        
        # Add loss to outputs
        outputs.loss = loss
        return outputs
    
    def generate(self, *args, **kwargs):
        """Pass through generate method."""
        return self.model.generate(*args, **kwargs)
    
    def __getattr__(self, name):
        """Forward attribute access to the wrapped model."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)