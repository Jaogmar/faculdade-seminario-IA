from __future__ import annotations

from pathlib import Path

from faster_whisper import WhisperModel

MODEL_SIZE = "base"


def load_model() -> WhisperModel:
    return WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")


def transcribe(model: WhisperModel, audio_path: str | Path) -> str:
    segments, _info = model.transcribe(str(audio_path), language="pt", beam_size=5)
    return " ".join(segment.text.strip() for segment in segments).strip()
