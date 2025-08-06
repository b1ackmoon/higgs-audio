"""LoRA trainer for HiggsAudio model."""

import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from torch.amp import autocast, GradScaler
from pathlib import Path
from typing import Optional, Dict, Any
import json
from tqdm import tqdm
from loguru import logger
from dataclasses import asdict

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel,
)
from transformers import AutoTokenizer, AutoConfig

from boson_multimodal.model.higgs_audio import HiggsAudioModel
from boson_multimodal.data_collator.higgs_audio_collator import HiggsAudioSampleCollator
from boson_multimodal.audio_processing.higgs_audio_tokenizer import load_higgs_audio_tokenizer
from lora_config import LoRAConfig
from data_loader import create_data_loader
from model_wrapper import HiggsAudioModelWrapper


class HiggsAudioLoRATrainer:
    """Trainer for LoRA fine-tuning of HiggsAudio model."""
    
    def __init__(self, config: LoRAConfig):
        """Initialize trainer.
        
        Args:
            config: LoRA training configuration
        """
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Initialize model and tokenizers
        self._setup_model_and_tokenizers()
        
        # Initialize data loaders
        self._setup_data_loaders()
        
        # Initialize optimizer and scheduler
        self._setup_optimization()
        
        # Initialize mixed precision
        self.scaler = GradScaler() if config.mixed_precision else None
        
        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float('inf')
    
    def _setup_model_and_tokenizers(self):
        """Setup model and tokenizers."""
        logger.info("Loading base model and tokenizers...")
        
        # Load tokenizers
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.base_model_path)
        self.model_config = AutoConfig.from_pretrained(self.config.base_model_path)
        
        # Load audio tokenizer
        audio_tokenizer_device = "cpu" if str(self.device) == "mps" else str(self.device)
        self.audio_tokenizer = load_higgs_audio_tokenizer(
            self.config.audio_tokenizer_path,
            device=audio_tokenizer_device
        )
        
        # Load base model
        base_model = HiggsAudioModel.from_pretrained(
            self.config.base_model_path,
            torch_dtype=torch.bfloat16 if self.config.mixed_precision else torch.float32,
            device_map=self.device,
        )
        
        # Wrap model for PEFT compatibility
        self.model = HiggsAudioModelWrapper(base_model)
        
        # Configure LoRA
        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=self.config.target_modules,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            # inference_mode=False,  # Ensure we're in training mode
        )
        
        # Apply LoRA to model
        logger.info("Applying LoRA to model...")
        self.model = get_peft_model(self.model, lora_config)
        print(type(self.model))
        # Enable gradient checkpointing if configured
        if self.config.use_gradient_checkpointing:
            try:
                self.model.gradient_checkpointing_enable()
            except:
                pass
        # Print trainable parameters
        self.model.print_trainable_parameters()
    
    def _setup_data_loaders(self):
        """Setup data loaders."""
        logger.info("Setting up data loaders...")
        
        # Create data collator
        self.collator = HiggsAudioSampleCollator(
            whisper_processor=None,
            audio_in_token_id=self.model_config.audio_in_token_idx,
            audio_out_token_id=self.model_config.audio_out_token_idx,
            audio_stream_bos_id=self.model_config.audio_stream_bos_id,
            audio_stream_eos_id=self.model_config.audio_stream_eos_id,
            encode_whisper_embed=self.model_config.encode_whisper_embed,
            pad_token_id=self.model_config.pad_token_id,
            return_audio_in_tokens=self.model_config.encode_audio_in_tokens,
            use_delay_pattern=self.model_config.use_delay_pattern,
            round_to=1,
            audio_num_codebooks=self.model_config.audio_num_codebooks,
        )
        
        # Create train loader
        self.train_loader = create_data_loader(
            dataset_path=self.config.dataset_path,
            tokenizer=self.tokenizer,
            audio_tokenizer=self.audio_tokenizer,
            collator=self.collator,
            batch_size=self.config.batch_size,
            mode="train",
            validation_split=self.config.validation_split,
        )
        
        # Create validation loader
        self.val_loader = create_data_loader(
            dataset_path=self.config.dataset_path,
            tokenizer=self.tokenizer,
            audio_tokenizer=self.audio_tokenizer,
            collator=self.collator,
            batch_size=self.config.batch_size,
            mode="val",
            validation_split=self.config.validation_split,
        )
    
    def _setup_optimization(self):
        """Setup optimizer and scheduler."""
        logger.info("Setting up optimizer and scheduler...")
        
        # Get trainable parameters
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        # Create optimizer
        self.optimizer = AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.01,
        )
        
        # Calculate total training steps
        num_training_steps = (
            len(self.train_loader) * self.config.num_epochs // 
            self.config.gradient_accumulation_steps
        )
        
        # Create scheduler
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=num_training_steps,
        )
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Single training step.
        
        Args:
            batch: Batch of data
        
        Returns:
            Loss value
        """
        # Move batch to device
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(self.device)
        
        # HiggsAudioModel expects 'label_ids' not 'labels'
        # No need to rename since our collator already uses 'label_ids'
        
        # Forward pass with mixed precision
        if self.config.mixed_precision:
            with autocast(device_type=str(self.device), dtype=torch.bfloat16):
                outputs = self.model(**batch)
                loss = outputs.loss
        else:
            outputs = self.model(**batch)
            loss = outputs.loss
        
        # Check if loss is None
        if loss is None:
            logger.warning("Loss is None! Check if model is calculating loss correctly.")
            logger.debug(f"Batch keys: {batch.keys()}")
            logger.debug(f"Has label_ids: {'label_ids' in batch}")
            if 'label_ids' in batch and batch['label_ids'] is not None:
                logger.debug(f"label_ids shape: {batch['label_ids'].shape}")
            if hasattr(outputs, 'logits') and outputs.logits is not None:
                logger.debug(f"Logits shape: {outputs.logits.shape}")
            # Create a dummy loss to continue training
            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        
        # Scale loss for gradient accumulation
        loss = loss / self.config.gradient_accumulation_steps
        
        # Backward pass
        if self.scaler:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        return loss.item() * self.config.gradient_accumulation_steps
    
    @torch.no_grad()
    def validate(self) -> float:
        """Validate model.
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(self.val_loader, desc="Validating"):
            if batch is None:
                continue
            
            batch_dict = asdict(batch)
            for k, v in batch_dict.items():
                if isinstance(v, torch.Tensor):
                    batch_dict[k] = v.to(self.device)
            
            if self.config.mixed_precision:
                with autocast(device_type=str(self.device), dtype=torch.bfloat16):
                    outputs = self.model(**batch_dict)
                    loss = outputs.loss
            else:
                outputs = self.model(**batch_dict)
                loss = outputs.loss
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        self.model.train()
        return avg_loss
    
    def save_checkpoint(self, path: Optional[str] = None):
        """Save model checkpoint.
        
        Args:
            path: Path to save checkpoint (uses default if None)
        """
        if path is None:
            path = Path(self.config.output_dir) / f"checkpoint-{self.global_step}"
        else:
            path = Path(path)
        
        path.mkdir(parents=True, exist_ok=True)
        
        # Save LoRA weights
        self.model.save_pretrained(path)
        
        # Save training state
        state = {
            "global_step": self.global_step,
            "current_epoch": self.current_epoch,
            "best_val_loss": self.best_val_loss,
            "config": asdict(self.config),
        }
        
        with open(path / "training_state.json", "w") as f:
            json.dump(state, f, indent=2)
        
        logger.info(f"Saved checkpoint to {path}")
    
    def train(self):
        """Main training loop."""
        logger.info("Starting training...")
        self.model.train()
        
        accumulation_counter = 0
        accumulated_loss = 0
        
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            epoch_loss = 0
            num_batches = 0
            
            progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.config.num_epochs}")
            
            for batch_idx, batch in enumerate(progress_bar):
                if batch is None:
                    continue
                
                # Convert batch to dict
                batch_dict = asdict(batch)
                
                # Training step
                loss = self.train_step(batch_dict)
                accumulated_loss += loss
                accumulation_counter += 1
                
                # Update weights after gradient accumulation
                if accumulation_counter == self.config.gradient_accumulation_steps:
                    # Gradient clipping
                    if self.config.max_grad_norm > 0:
                        if self.scaler:
                            self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.config.max_grad_norm
                        )
                    
                    # Optimizer step
                    if self.scaler:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    
                    # Update metrics
                    avg_loss = accumulated_loss / self.config.gradient_accumulation_steps
                    epoch_loss += avg_loss
                    num_batches += 1
                    
                    # Reset accumulation
                    accumulation_counter = 0
                    accumulated_loss = 0
                    
                    # Update progress bar
                    progress_bar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "lr": f"{self.scheduler.get_last_lr()[0]:.2e}"
                    })
                    
                    # Logging
                    if self.global_step % self.config.logging_steps == 0:
                        logger.info(
                            f"Step {self.global_step}: loss={avg_loss:.4f}, "
                            f"lr={self.scheduler.get_last_lr()[0]:.2e}"
                        )
                    
                    # Save checkpoint
                    if self.global_step % self.config.save_steps == 0:
                        self.save_checkpoint()
                    
                    # Validation
                    if self.global_step % self.config.eval_steps == 0:
                        val_loss = self.validate()
                        logger.info(f"Validation loss: {val_loss:.4f}")
                        
                        # Save best model
                        if val_loss < self.best_val_loss:
                            self.best_val_loss = val_loss
                            best_path = Path(self.config.output_dir) / "best_model"
                            self.save_checkpoint(best_path)
                            logger.info(f"New best model saved with val_loss={val_loss:.4f}")
                    
                    self.global_step += 1
            
            # Epoch summary
            avg_epoch_loss = epoch_loss / max(num_batches, 1)
            logger.info(f"Epoch {epoch+1} completed. Average loss: {avg_epoch_loss:.4f}")
        
        # Save final model
        final_path = Path(self.config.final_model_dir)
        self.save_checkpoint(final_path)
        logger.info(f"Training completed! Final model saved to {final_path}")
    
    def merge_and_save(self, output_path: Optional[str] = None):
        """Merge LoRA weights with base model and save.
        
        Args:
            output_path: Path to save merged model
        """
        if output_path is None:
            output_path = Path(self.config.final_model_dir) / "merged_model"
        else:
            output_path = Path(output_path)
        
        logger.info("Merging LoRA weights with base model...")
        
        # Merge LoRA weights
        merged_model = self.model.merge_and_unload()
        
        # Save merged model
        output_path.mkdir(parents=True, exist_ok=True)
        merged_model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(output_path)
        
        logger.info(f"Merged model saved to {output_path}")
