"""Abstract base class for TTS backends."""

from abc import ABC, abstractmethod
from typing import Tuple, Optional, Dict, Any
import numpy as np


class TTSBackend(ABC):
    """
    Abstract base class for TTS model backends.
    
    All TTS implementations should inherit from this class and implement
    the generate() method.
    """
    
    def __init__(self, **kwargs):
        """
        Initialize the TTS backend.
        
        Args:
            **kwargs: Backend-specific configuration parameters
        """
        self.config = kwargs
    
    @abstractmethod
    def generate(
        self,
        text: str,
        language: Optional[str] = None,
        **kwargs
    ) -> Tuple[np.ndarray, int]:
        """
        Generate speech from text.
        
        Args:
            text: Input text to synthesize
            language: Target language (if applicable)
            **kwargs: Additional generation parameters
        
        Returns:
            Tuple of (audio_array, sample_rate)
            - audio_array: numpy array of audio samples (float32, range [-1, 1])
            - sample_rate: sampling rate in Hz
        """
        pass
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get information about the backend.
        
        Returns:
            Dictionary containing backend metadata
        """
        return {
            "backend_name": self.__class__.__name__,
            "config": self.config
        }
