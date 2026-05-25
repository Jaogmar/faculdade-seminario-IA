from __future__ import annotations

import os

import tiktoken
from groq import Groq

MODEL = "llama-3.3-70b-versatile"
CHUNK_TOKENS = 3000

PARTIAL_PROMPT = (
    "Você é um assistente educacional. Resuma o trecho de material didático "
    "abaixo em português brasileiro, preservando definições, fórmulas, exemplos "
    "e conclusões. Seja conciso mas completo. Use tópicos quando ajudar."
)

FINAL_PROMPT = (
    "Você é um assistente educacional. Os textos abaixo são resumos parciais "
    "de diferentes partes de um mesmo material de estudo. Consolide tudo em "
    "um único resumo final em português brasileiro, organizado em seções com "
    "títulos curtos (use markdown com ##). Destaque os conceitos-chave, "
    "definições e conclusões. Evite repetição."
)


def _client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY não configurada. Veja o .env.example.")
    return Groq(api_key=api_key)


def _encoder():
    return tiktoken.get_encoding("cl100k_base")


def _split_by_tokens(text: str, max_tokens: int = CHUNK_TOKENS) -> list[str]:
    enc = _encoder()
    tokens = enc.encode(text)
    if len(tokens) <= max_tokens:
        return [text]
    blocks: list[str] = []
    for i in range(0, len(tokens), max_tokens):
        blocks.append(enc.decode(tokens[i : i + max_tokens]))
    return blocks


def _call(system_prompt: str, user_content: str) -> str:
    response = _client().chat.completions.create(
        model=MODEL,
        temperature=0.3,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    return response.choices[0].message.content.strip()


def summarize(text: str, progress_cb=None) -> str:
    text = text.strip()
    if not text:
        return "PDF sem texto extraível."

    blocks = _split_by_tokens(text, CHUNK_TOKENS)

    if len(blocks) == 1:
        if progress_cb:
            progress_cb(0.5, "Gerando resumo...")
        out = _call(PARTIAL_PROMPT, blocks[0])
        if progress_cb:
            progress_cb(1.0, "Concluído.")
        return out

    partials: list[str] = []
    for i, block in enumerate(blocks):
        if progress_cb:
            progress_cb(i / (len(blocks) + 1), f"Resumindo parte {i + 1}/{len(blocks)}...")
        partials.append(_call(PARTIAL_PROMPT, block))

    if progress_cb:
        progress_cb(len(blocks) / (len(blocks) + 1), "Consolidando resumo final...")
    combined = "\n\n---\n\n".join(
        f"### Parte {i + 1}\n{p}" for i, p in enumerate(partials)
    )
    final = _call(FINAL_PROMPT, combined)
    if progress_cb:
        progress_cb(1.0, "Concluído.")
    return final
