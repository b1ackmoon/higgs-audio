"""LoRA configuration for HiggsAudio model fine-tuning."""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class LoRAConfig:
    """Configuration for LoRA fine-tuning."""
    
    # LoRA hyperparameters
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.1
    
    # Target modules for LoRA
    target_modules: List[str] = None
    
    # Training hyperparameters
    learning_rate: float = 1e-4
    num_epochs: int = 10
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    
    # Model paths
    base_model_path: str = "/root/autodl-tmp/Pretrained_Models/bosonai/higgs-audio-v2-generation-3B-base"
    audio_tokenizer_path: str = "/root/autodl-tmp/Pretrained_Models/bosonai/higgs-audio-v2-tokenizer"
    
    # Output paths
    output_dir: str = "/root/higgs-audio/pvc_checkpoints"
    final_model_dir: str = "/root/higgs-audio/pvc_output"
    
    # Dataset
    dataset_path: str = "/root/higgs-audio/dataset_new.json"
    validation_split: float = 0.1
    
    # Device and precision
    device: str = "cuda"
    mixed_precision: bool = True
    use_gradient_checkpointing: bool = True
    
    # Logging
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 50
    
    # Audio generation settings
    max_audio_length: int = 1024
    audio_sample_rate: int = 24000
    
    # Timbre loss settings
    use_timbre_loss: bool = False
    timbre_loss_weight: float = 0.1
    timbre_loss_type: str = "l1"  # "l1" or "l2"
    normalize_acoustic_features: bool = False
    use_soft_codes_for_timbre: bool = True  # Use Gumbel-Softmax for differentiable code extraction
    timbre_loss_warmup_steps: int = 0  # Number of steps before applying timbre loss
    timbre_loss_temperature: float = 1.0  # Temperature for Gumbel-Softmax
    
    def __post_init__(self):
        """Initialize target modules if not specified."""
        if self.target_modules is None:
            # Target attention and FFN layers in the LLaMA backbone
            self.target_modules = [
                "q_proj",
                "v_proj", 
                "k_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]


def get_default_lora_config():
    """Get default LoRA configuration."""
    return LoRAConfig()


def get_pvc_lora_config():
    """Get configuration for Personal Voice Clone fine-tuning."""
    config = LoRAConfig()
    config.lora_rank = 8  # Reduced rank to fit in 24GB memory
    config.lora_alpha = 16
    config.learning_rate = 1e-4  # Moderate learning rate
    config.num_epochs = 10  # Reasonable epochs for testing
    config.batch_size = 1  # Small batch size for memory
    config.gradient_accumulation_steps = 8  # Effective batch size of 8
    config.mixed_precision = True  # Enable for memory efficiency
    config.gradient_checkpointing = True  # Save memory
    
    # Enable timbre loss for voice cloning
    config.use_timbre_loss = True
    config.timbre_loss_weight = 0.5  # Higher weight for voice cloning
    config.timbre_loss_type = "l1"
    config.normalize_acoustic_features = False
    config.use_soft_codes_for_timbre = True
    config.timbre_loss_warmup_steps = 100  # Warmup before applying timbre loss
    
    return config