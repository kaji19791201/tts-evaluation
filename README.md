# TTS Evaluation Framework

A model-agnostic framework for evaluating Text-to-Speech (TTS) systems.

## Features

- **Pluggable TTS Backends**: Easy integration with any TTS model (Qwen3-TTS, StyleTTS2, OpenAI TTS, etc.)
- **Standardized Metrics**: WER (Word Error Rate), duration consistency, voice stability
- **Reproducible Experiments**: Configuration-based experiment management
- **Chunk Size Optimization**: Find optimal text chunking for your TTS model

## Installation

```bash
pip install -e .
```

## Quick Start

### 1. Evaluate a TTS Model

```python
from tts_eval.backends.qwen3_tts import Qwen3TTSBackend
from tts_eval.metrics.wer import WERMetric

# Initialize backend
backend = Qwen3TTSBackend(
    model_path="path/to/model",
    voice_profile="path/to/voice.pt"
)

# Run evaluation
metric = WERMetric()
result = metric.evaluate(
    backend=backend,
    text="こんにちは、世界。",
    reference_audio="path/to/reference.wav"
)

print(f"WER: {result['wer']:.4f}")
```

### 2. Optimize Chunk Size

```bash
python -m tts_eval.experiments.chunk_size_optimization \
    --backend qwen3_tts \
    --model-path ./data/checkpoints/Qwen3-TTS-12Hz-1.7B-Base \
    --voice-profile ./data/voices/s-01.pt \
    --test-text "$(cat test_script.txt)" \
    --chunk-sizes 100,300,500,1000
```

## Architecture

```
tts_eval/
├── backends/           # TTS model adapters
│   ├── base.py         # Abstract base class
│   ├── qwen3_tts.py    # Qwen3-TTS implementation
│   └── ...
├── metrics/            # Evaluation metrics
│   ├── wer.py          # Word Error Rate (Whisper + jiwer)
│   ├── duration.py     # Duration consistency
│   └── consistency.py  # Voice stability
└── experiments/        # Experiment scripts
    ├── chunk_size_optimization.py
    └── voice_stability_test.py
```

## Adding a New TTS Backend

1. Create a new file in `tts_eval/backends/`
2. Inherit from `TTSBackend` base class
3. Implement `generate()` method

Example:

```python
from tts_eval.backends.base import TTSBackend

class MyTTSBackend(TTSBackend):
    def generate(self, text: str, **kwargs) -> tuple[np.ndarray, int]:
        # Your TTS generation logic
        wav, sample_rate = my_tts_model.synthesize(text)
        return wav, sample_rate
```

## License

MIT
