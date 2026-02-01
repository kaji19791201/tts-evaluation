"""API-based TTS backend implementation."""

import requests
import base64
import numpy as np
import io
import scipy.io.wavfile as wavfile
from typing import Tuple, Optional, Dict, Any

from tts_eval.backends.base import TTSBackend


class APITTSBackend(TTSBackend):
    """
    Backend that communicates with a TTS inference server via HTTP API.
    """
    
    def __init__(
        self,
        api_url: str = "http://localhost:8000/generate",
        voice_profile_path: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize API backend.
        
        Args:
            api_url: URL of the TTS generation endpoint
            voice_profile_path: Path to the voice profile (resolved on server side)
            **kwargs: Additional configuration
        """
        super().__init__(
            api_url=api_url,
            voice_profile_path=voice_profile_path,
            **kwargs
        )
        self.api_url = api_url
        self.voice_profile_path = voice_profile_path
    
    def generate(
        self,
        text: str,
        language: Optional[str] = "Japanese",
        **kwargs
    ) -> Tuple[np.ndarray, int]:
        """
        Generate speech via API request.
        
        Args:
            text: Input text
            language: Target language
            **kwargs: Additional parameters (temperature, etc.)
        
        Returns:
            Tuple of (audio_array, sample_rate)
        """
        payload = {
            "text": text,
            "voice_profile_path": self.voice_profile_path,
            "language": language,
            "temperature": kwargs.get("temperature", 0.9)
        }
        
        response = requests.post(self.api_url, json=payload, timeout=600) # 10 minute timeout
        
        if response.status_code != 200:
            raise Exception(f"API Error ({response.status_code}): {response.text}")
        
        data = response.json()
        audio_bytes = base64.b64decode(data["audio_base64"])
        sample_rate, audio_int16 = wavfile.read(io.BytesIO(audio_bytes))
        
        # Convert to float32
        audio_float32 = audio_int16.astype(np.float32) / 32767.0
        
        return audio_float32, sample_rate
