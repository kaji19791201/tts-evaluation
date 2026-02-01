# TTS Evaluation Framework

A model-agnostic, decoupled framework for evaluating Text-to-Speech (TTS) systems.

## Features

- **Decoupled Architecture**: Evaluate TTS models without installing heavy deep learning libraries (`torch`, `transformers`) in the evaluation environment.
- **API-based Evaluation**: Communicate with TTS engines via HTTP API.
- **Standardized Metrics**: 
    - **WER (Word Error Rate)**: Accuracy of synthesized speech using Whisper.
    - **Stability Analysis**: Mean and Standard Deviation across multiple trials.
- **Rich Test Samples**: Includes standardized Japanese test sentences from ITA and JSUT corpora.

## Installation

```bash
# Evaluate-only environment (Lightweight)
cd tts-evaluation
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Quick Start

### 1. Start TTS Inference Server

In your TTS model repository (e.g., `qwen3-tts`):
```bash
python scripts/podcast/inference_server.py
```

### 2. Run Evaluation Experiment

```bash
python -m tts_eval.experiments.chunk_size_optimization \
    --api-url http://localhost:8000/generate \
    --voice-profile path/to/voice/profile.pt \
    --num-trials 3
```

## Architecture

```
tts_eval/
├── backends/           # TTS model adapters
│   ├── base.py         # Abstract base class
│   └── api.py          # API-based decoupled backend
├── metrics/            # Evaluation metrics
│   └── wer.py          # Word Error Rate (Whisper + jiwer)
└── experiments/        # Experiment scripts
    └── chunk_size_optimization.py
data/
└── samples.json        # Standardized test sentences (ITA, JSUT, etc.)
```

## License

MIT
