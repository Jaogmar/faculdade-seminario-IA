from __future__ import annotations

import re
from pathlib import Path

from gtts import gTTS

AUDIO_DIR = Path("data/audio")
MAX_CHARS = 4000


def _split_for_tts(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[\.!?])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            for i in range(0, len(sentence), max_chars):
                chunks.append(sentence[i : i + max_chars])
            continue
        if len(current) + len(sentence) + 1 <= max_chars:
            current = f"{current} {sentence}".strip() if current else sentence
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def synthesize(text: str, out_name: str) -> Path:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    out_path = AUDIO_DIR / f"{out_name}.mp3"

    parts = _split_for_tts(text)
    if not parts:
        raise ValueError("Texto vazio para síntese.")

    with open(out_path, "wb") as fout:
        for part in parts:
            tts = gTTS(text=part, lang="pt", tld="com.br")
            tts.write_to_fp(fout)
    return out_path
