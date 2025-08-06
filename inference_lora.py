#!/usr/bin/env python
"""Inference script for HiggsAudio with LoRA weights."""

import argparse
import sys
import os
from pathlib import Path
import torch
import soundfile as sf
from loguru import logger
import warnings

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from peft import PeftModel
from transformers import AutoTokenizer, AutoConfig
from boson_multimodal.model.higgs_audio import HiggsAudioModel
from boson_multimodal.audio_processing.higgs_audio_tokenizer import load_higgs_audio_tokenizer
from boson_multimodal.data_types import Message, ChatMLSample, AudioContent, TextContent
from boson_multimodal.dataset.chatml_dataset import prepare_chatml_sample
from boson_multimodal.data_collator.higgs_audio_collator import HiggsAudioSampleCollator
from boson_multimodal.model.higgs_audio.utils import revert_delay_pattern
from dataclasses import asdict


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Generate audio using LoRA-finetuned HiggsAudio")
    
    # Model paths
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="/root/autodl-tmp/Pretrained_Models/bosonai/higgs-audio-v2-generation-3B-base",
        help="Path to base HiggsAudio model"
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        required=True,
        help="Path to LoRA weights"
    )
    parser.add_argument(
        "--audio_tokenizer_path",
        type=str,
        default="/root/autodl-tmp/Pretrained_Models/bosonai/higgs-audio-v2-tokenizer",
        help="Path to audio tokenizer"
    )
    
    # Generation parameters
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Text to synthesize"
    )
    parser.add_argument(
        "--ref_audio",
        type=str,
        default=None,
        help="Reference audio for voice cloning (optional)"
    )
    parser.add_argument(
        "--ref_text",
        type=str,
        default=None,
        help="Text corresponding to reference audio"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="lora_output.wav",
        help="Output audio file path"
    )
    
    # Generation settings
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=2048,
        help="Maximum number of tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=50,
        help="Top-k sampling"
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Top-p (nucleus) sampling"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed"
    )
    
    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu", "mps"],
        help="Device to use"
    )
    
    return parser.parse_args()


class LoRAInferenceEngine:
    """Inference engine for LoRA-finetuned HiggsAudio."""
    
    def __init__(
        self,
        base_model_path: str,
        lora_path: str,
        audio_tokenizer_path: str,
        device: str = "cuda",
    ):
        """Initialize inference engine.
        
        Args:
            base_model_path: Path to base model
            lora_path: Path to LoRA weights
            audio_tokenizer_path: Path to audio tokenizer
            device: Device to use
        """
        self.device = self._setup_device(device)
        logger.info(f"Using device: {self.device}")
        
        # Load tokenizers
        logger.info("Loading tokenizers...")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        self.config = AutoConfig.from_pretrained(base_model_path)
        
        # Load audio tokenizer
        audio_tokenizer_device = "cpu" if str(self.device) == "mps" else str(self.device)
        self.audio_tokenizer = load_higgs_audio_tokenizer(
            audio_tokenizer_path,
            device=audio_tokenizer_device
        )
        
        # Load base model
        logger.info("Loading base model...")
        self.model = HiggsAudioModel.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
        )
        
        # Load LoRA weights
        logger.info(f"Loading LoRA weights from {lora_path}...")
        self.model = PeftModel.from_pretrained(self.model, lora_path)
        self.model.eval()
        
        # Setup collator
        self.collator = HiggsAudioSampleCollator(
            whisper_processor=None,
            audio_in_token_id=self.config.audio_in_token_idx,
            audio_out_token_id=self.config.audio_out_token_idx,
            audio_stream_bos_id=self.config.audio_stream_bos_id,
            audio_stream_eos_id=self.config.audio_stream_eos_id,
            encode_whisper_embed=self.config.encode_whisper_embed,
            pad_token_id=self.config.pad_token_id,
            return_audio_in_tokens=self.config.encode_audio_in_tokens,
            use_delay_pattern=self.config.use_delay_pattern,
            round_to=1,
            audio_num_codebooks=self.config.audio_num_codebooks,
        )
    
    def _setup_device(self, device: str) -> torch.device:
        """Setup device for inference."""
        if device == "cuda" and torch.cuda.is_available():
            return torch.device("cuda:0")
        elif device == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    
    @torch.inference_mode()
    def generate(
        self,
        text: str,
        ref_audio: str = None,
        ref_text: str = None,
        max_new_tokens: int = 2048,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.95,
        seed: int = 123,
    ):
        """Generate audio from text.
        
        Args:
            text: Text to synthesize
            ref_audio: Reference audio path (optional)
            ref_text: Reference text (optional)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Top-p sampling
            seed: Random seed
        
        Returns:
            Tuple of (audio_waveform, sample_rate)
        """
        # Set random seed
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        
        # Prepare messages
        messages = []
        audio_ids = []
        
        # Add system message
        system_message = Message(
            role="system",
            content="Generate audio following instruction.",
        )
        messages.append(system_message)
        
        # Add reference audio if provided
        if ref_audio and ref_text:
            logger.info(f"Using reference audio: {ref_audio}")
            
            # Encode reference audio
            ref_audio_tokens = self.audio_tokenizer.encode(ref_audio)
            audio_ids.append(ref_audio_tokens)
            
            # Add reference messages
            messages.append(
                Message(
                    role="user",
                    content=ref_text,
                )
            )
            messages.append(
                Message(
                    role="assistant",
                    content=AudioContent(audio_url=ref_audio),
                )
            )
        
        # Add generation request
        messages.append(
            Message(
                role="user",
                content=text,
            )
        )
        
        # Prepare input
        chatml_sample = ChatMLSample(messages=messages)
        input_tokens, _, _, _ = prepare_chatml_sample(chatml_sample, self.tokenizer)
        
        # Add assistant header
        assistant_header = self.tokenizer.encode(
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
            add_special_tokens=False
        )
        input_tokens.extend(assistant_header)
        
        logger.info("Input text prepared for generation")
        logger.info(f"Input tokens: {len(input_tokens)}")
        
        # Prepare batch
        from boson_multimodal.dataset.chatml_dataset import ChatMLDatasetSample
        
        sample = ChatMLDatasetSample(
            input_ids=torch.LongTensor(input_tokens),
            label_ids=None,
            audio_ids_concat=torch.concat([ele.cpu() for ele in audio_ids], dim=1) if audio_ids else None,
            audio_ids_start=torch.cumsum(
                torch.tensor([0] + [ele.shape[1] for ele in audio_ids], dtype=torch.long), dim=0
            ) if audio_ids else None,
            audio_waveforms_concat=None,
            audio_waveforms_start=None,
            audio_sample_rate=None,
            audio_speaker_indices=None,
        )
        
        batch_data = self.collator([sample])
        batch = asdict(batch_data)
        
        # Move to device
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.contiguous().to(self.device)
        
        # Generate
        logger.info("Generating audio...")
        outputs = self.model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_strings=["<|end_of_text|>", "<|eot_id|>"],
            tokenizer=self.tokenizer,
            seed=seed,
        )
        
        # Process outputs
        audio_out_ids_list = []
        for ele in outputs[1]:
            audio_out_ids = ele
            if self.config.use_delay_pattern:
                audio_out_ids = revert_delay_pattern(audio_out_ids)
            audio_out_ids_list.append(
                audio_out_ids.clip(0, self.audio_tokenizer.codebook_size - 1)[:, 1:-1]
            )
        
        # Concatenate audio
        concat_audio_ids = torch.concat(audio_out_ids_list, dim=1)
        
        # Move to CPU for decoding
        if concat_audio_ids.device.type in ["mps", "cuda"]:
            concat_audio_ids = concat_audio_ids.detach().cpu()
        
        # Decode audio
        waveform = self.audio_tokenizer.decode(concat_audio_ids.unsqueeze(0))[0, 0]
        
        return waveform, 24000


def main():
    """Main inference function."""
    args = parse_args()
    
    # Suppress warnings
    warnings.filterwarnings("ignore")
    
    # Setup logging
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    
    # Check device
    if args.device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        args.device = "cpu"
    
    # Initialize inference engine
    logger.info("Initializing inference engine...")
    engine = LoRAInferenceEngine(
        base_model_path=args.base_model_path,
        lora_path=args.lora_path,
        audio_tokenizer_path=args.audio_tokenizer_path,
        device=args.device,
    )
    
    # Generate audio
    logger.info(f"Generating audio for text: {args.text}")
    waveform, sample_rate = engine.generate(
        text=args.text,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
    )
    
    # Save audio
    sf.write(args.output_path, waveform, sample_rate)
    logger.info(f"Audio saved to {args.output_path}")
    logger.info(f"Sample rate: {sample_rate} Hz")
    logger.info(f"Duration: {len(waveform) / sample_rate:.2f} seconds")


if __name__ == "__main__":
    main()