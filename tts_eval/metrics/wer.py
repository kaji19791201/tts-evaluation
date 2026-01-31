"""Word Error Rate (WER) metric using Whisper."""

from typing import Dict, Any, Optional
import numpy as np

try:
    import whisper
    import jiwer
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False


class WERMetric:
    """
    Calculate Word Error Rate using Whisper for transcription.
    """
    
    def __init__(self, whisper_model: str = "base"):
        """
        Initialize WER metric.
        
        Args:
            whisper_model: Whisper model size ("tiny", "base", "small", "medium", "large")
        """
        if not WHISPER_AVAILABLE:
            raise ImportError(
                "Whisper and jiwer are required for WER calculation. "
                "Install with: pip install openai-whisper jiwer"
            )
        
        self.model = whisper.load_model(whisper_model)
    
    def transcribe(self, audio_path: str, language: str = "ja") -> str:
        """
        Transcribe audio file using Whisper.
        
        Args:
            audio_path: Path to audio file
            language: Language code
        
        Returns:
            Transcribed text
        """
        result = self.model.transcribe(audio_path, language=language)
        return result["text"]
    
    def calculate_wer(self, reference: str, hypothesis: str) -> float:
        """
        Calculate Word Error Rate.
        
        Args:
            reference: Ground truth text
            hypothesis: Transcribed text
        
        Returns:
            WER score (0.0 = perfect, higher = worse)
        """
        return jiwer.wer(reference, hypothesis)
    
    def evaluate(
        self,
        audio_path: str,
        reference_text: str,
        language: str = "ja"
    ) -> Dict[str, Any]:
        """
        Evaluate audio against reference text.
        
        Args:
            audio_path: Path to generated audio
            reference_text: Ground truth text
            language: Language code
        
        Returns:
            Dictionary with WER and transcription
        """
        transcription = self.transcribe(audio_path, language=language)
        wer = self.calculate_wer(reference_text, transcription)
        
        return {
            "wer": wer,
            "reference": reference_text,
            "transcription": transcription
        }
