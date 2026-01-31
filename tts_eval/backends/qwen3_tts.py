"""Qwen3-TTS backend implementation."""

import sys
from pathlib import Path
from typing import Tuple, Optional, List
import numpy as np
import torch

from tts_eval.backends.base import TTSBackend


class Qwen3TTSBackend(TTSBackend):
    """
    Backend for Qwen3-TTS models.
    
    Supports voice cloning with .pt voice profiles.
    """
    
    def __init__(
        self,
        model_path: str,
        voice_profile: Optional[str] = None,
        device: str = "mps",
        dtype: str = "float16",
        **kwargs
    ):
        """
        Initialize Qwen3-TTS backend.
        
        Args:
            model_path: Path to Qwen3-TTS model directory
            voice_profile: Path to .pt voice profile file
            device: Device to run on ("cuda", "mps", "cpu")
            dtype: Model dtype ("float16", "bfloat16", "float32")
            **kwargs: Additional configuration
        """
        super().__init__(
            model_path=model_path,
            voice_profile=voice_profile,
            device=device,
            dtype=dtype,
            **kwargs
        )
        
        # Import Qwen3-TTS (assumes it's installed or in path)
        try:
            from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem
            self.Qwen3TTSModel = Qwen3TTSModel
            self.VoiceClonePromptItem = VoiceClonePromptItem
        except ImportError:
            raise ImportError(
                "qwen_tts not found. Please install Qwen3-TTS or add it to PYTHONPATH."
            )
        
        # Load model
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32
        }
        
        self.model = self.Qwen3TTSModel.from_pretrained(
            model_path,
            device_map=device,
            dtype=dtype_map.get(dtype, torch.float16)
        )
        
        # Load voice profile if provided
        self.voice_prompt = None
        if voice_profile:
            self.voice_prompt = self._load_voice_profile(voice_profile)
    
    def _load_voice_profile(self, voice_path: str) -> List:
        """Load voice profile from .pt file."""
        payload = torch.load(voice_path, map_location="cpu", weights_only=True)
        items = []
        for d in payload["items"]:
            items.append(self.VoiceClonePromptItem(
                ref_code=torch.tensor(d["ref_code"]) if d.get("ref_code") is not None else None,
                ref_spk_embedding=torch.tensor(d["ref_spk_embedding"]) if d.get("ref_spk_embedding") is not None else None,
                x_vector_only_mode=bool(d.get("x_vector_only_mode", False)),
                icl_mode=bool(d.get("icl_mode", True)),
                ref_text=d.get("ref_text"),
            ))
        return items
    
    def generate(
        self,
        text: str,
        language: Optional[str] = "Japanese",
        **kwargs
    ) -> Tuple[np.ndarray, int]:
        """
        Generate speech using Qwen3-TTS.
        
        Args:
            text: Input text
            language: Target language
            **kwargs: Additional generation parameters
        
        Returns:
            Tuple of (audio_array, sample_rate)
        """
        if self.voice_prompt is None:
            raise ValueError("Voice profile not loaded. Provide voice_profile during initialization.")
        
        wavs, sr = self.model.generate_voice_clone(
            text=text,
            language=language,
            voice_clone_prompt=self.voice_prompt,
            **kwargs
        )
        
        return wavs[0], sr
