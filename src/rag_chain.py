from __future__ import annotations

import os

from groq import Groq

MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = (
    "Você é um tutor educacional paciente e didático. "
    "Responda à pergunta do aluno usando APENAS o contexto fornecido, "
    "que foi extraído de um material de estudo em PDF. "
    "Se a resposta não estiver no contexto, diga claramente que a informação "
    "não foi encontrada no documento. Cite trechos curtos entre aspas quando "
    "fortalecer a resposta. Use português brasileiro, linguagem clara e "
    "exemplos quando ajudar a compreensão."
)


def _client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY não configurada. Veja o .env.example.")
    return Groq(api_key=api_key)


def answer(question: str, context_chunks: list[str]) -> str:
    if not context_chunks:
        return "Nenhum trecho relevante encontrado no PDF para responder a essa pergunta."

    context_block = "\n\n---\n\n".join(
        f"[Trecho {i + 1}]\n{chunk}" for i, chunk in enumerate(context_chunks)
    )
    print(context_block)  # Para debug, pode ser removido depois
    user_msg = (
        f"Contexto extraído do PDF:\n\n{context_block}\n\n"
        f"Pergunta do aluno: {question}\n\n"
        "Responda em português brasileiro."
    )

    response = _client().chat.completions.create(
        model=MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    )
    return response.choices[0].message.content.strip()
