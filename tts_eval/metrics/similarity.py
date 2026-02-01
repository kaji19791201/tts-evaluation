"""Speaker Similarity metric using SpeechBrain's ECAPA-TDNN."""

import torch
import torchaudio
from typing import Dict, Any, Optional
import numpy as np

try:
    from speechbrain.inference.speaker import SpeakerRecognition
    SPEECHBRAIN_AVAILABLE = True
except ImportError:
    SPEECHBRAIN_AVAILABLE = False


class SimilarityMetric:
    """
    Calculate Speaker Similarity between two audio files using SpeechBrain ECAPA-TDNN.
    """
    
    def __init__(self, model_source: str = "speechbrain/spkrec-ecapa-voxceleb", device: str = "cpu"):
        """
        Initialize Similarity metric.
        
        Args:
            model_source: SpeechBrain model source
            device: Device to run on ('cpu', 'cuda', 'mps')
        """
        if not SPEECHBRAIN_AVAILABLE:
            raise ImportError(
                "SpeechBrain and torchaudio are required for similarity calculation. "
                "Install with: pip install speechbrain torchaudio"
            )
        
        # Ensure device availability
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
            
        self.model = SpeakerRecognition.from_hparams(
            source=model_source,
            run_opts={"device": device}
        )
    
    def calculate_similarity(self, audio_path1: str, audio_path2: str) -> float:
        """
        Calculate cosine similarity between two audio files.
        
        Args:
            audio_path1: Path to the first audio file
            audio_path2: Path to the second audio file
        
        Returns:
            Cosine similarity score (0.0 to 1.0)
        """
        score, prediction = self.model.verify_files(audio_path1, audio_path2)
        # SpeechBrain verify_files returns a score tensor [1]
        return float(score.item())
    
    def evaluate(
        self,
        generated_audio_path: str,
        reference_audio_path: str
    ) -> Dict[str, Any]:
        """
        Evaluate generated audio against a reference speaker audio.
        
        Args:
            generated_audio_path: Path to the synthesized audio
            reference_audio_path: Path to the original (基準) speaker audio
        
        Returns:
            Dictionary with similarity score
        """
        similarity = self.calculate_similarity(generated_audio_path, reference_audio_path)
        
        return {
            "similarity": similarity,
            "reference_file": reference_audio_path
        }
