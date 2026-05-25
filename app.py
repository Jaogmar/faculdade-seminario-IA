from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src import pdf_loader, rag_chain, summarizer, tts, vector_store

load_dotenv()

st.set_page_config(
    page_title="EduTech Pro",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource(show_spinner="Carregando modelo de embeddings...")
def get_embedder():
    return vector_store.load_embedder()


@st.cache_resource(show_spinner="Conectando ao banco vetorial...")
def get_chroma_client():
    return vector_store.load_client()


@st.cache_resource(show_spinner="Carregando modelo Whisper (primeira vez baixa ~150 MB)...")
def get_whisper_model():
    from src import stt
    return stt.load_model()


@st.cache_data(show_spinner=False)
def cached_extract_and_chunk(file_bytes: bytes) -> tuple[str, list[str], str]:
    text = pdf_loader.extract_text(file_bytes)
    chunks = pdf_loader.chunk_text(text)
    pdf_id = pdf_loader.file_hash(file_bytes)
    return text, chunks, pdf_id


@st.cache_data(show_spinner=False)
def cached_summary(pdf_id: str, text: str) -> str:
    return summarizer.summarize(text)


def ensure_indexed(pdf_id: str, chunks: list[str]) -> None:
    client = get_chroma_client()
    collection = vector_store.get_or_create_collection(client, pdf_id)
    if not vector_store.collection_is_populated(collection):
        embedder = get_embedder()
        vector_store.add_chunks(collection, embedder, chunks)
    st.session_state["collection"] = collection


def header():
    st.title("📚 EduTech Pro")
    st.caption(
        "Resumo, leitura em áudio e perguntas com IA para PDFs de estudo. "
        "RAG + Groq Llama 3.3 70B + ChromaDB + gTTS + Whisper."
    )


def check_api_key() -> bool:
    if not os.getenv("GROQ_API_KEY"):
        st.error(
            "⚠️ Variável `GROQ_API_KEY` não configurada. "
            "Copie `.env.example` para `.env` e adicione sua chave Groq "
            "(grátis em https://console.groq.com/keys)."
        )
        return False
    return True


def sidebar() -> None:
    with st.sidebar:
        st.header("📥 Upload do PDF")
        uploaded = st.file_uploader("Selecione um arquivo PDF", type=["pdf"])

        if uploaded is not None:
            file_bytes = uploaded.read()
            with st.spinner("Extraindo texto e dividindo em trechos..."):
                text, chunks, pdf_id = cached_extract_and_chunk(file_bytes)

            if not text:
                st.error("Não foi possível extrair texto deste PDF. Ele pode ser apenas imagens (precisaria de OCR).")
                return

            with st.spinner("Indexando trechos no banco vetorial..."):
                ensure_indexed(pdf_id, chunks)

            st.session_state["pdf_text"] = text
            st.session_state["pdf_chunks"] = chunks
            st.session_state["pdf_id"] = pdf_id
            st.session_state["pdf_name"] = uploaded.name

            st.success(f"✅ PDF indexado: **{uploaded.name}**")
            st.caption(f"{len(chunks)} trechos · {len(text):,} caracteres · id `{pdf_id[:8]}`")

        if "pdf_id" in st.session_state:
            st.divider()
            if st.button("🗑️ Limpar sessão", use_container_width=True):
                for key in ("pdf_text", "pdf_chunks", "pdf_id", "pdf_name", "collection", "summary", "answer", "asked_question"):
                    st.session_state.pop(key, None)
                st.rerun()


def tab_summary() -> None:
    if "pdf_id" not in st.session_state:
        st.info("📎 Faça upload de um PDF na barra lateral para começar.")
        return

    pdf_id = st.session_state["pdf_id"]
    text = st.session_state["pdf_text"]

    col1, col2 = st.columns([3, 1])
    with col1:
        st.subheader("📄 Resumo do material")
    with col2:
        gerar = st.button("✨ Gerar resumo", use_container_width=True, type="primary")

    if gerar:
        progress = st.progress(0.0, text="Iniciando...")

        def update(p, msg):
            progress.progress(min(max(p, 0.0), 1.0), text=msg)

        try:
            with st.spinner("Resumindo com Llama 3.3 70B..."):
                summary = summarizer.summarize(text, progress_cb=update)
            st.session_state["summary"] = summary
            progress.empty()
        except Exception as e:
            progress.empty()
            st.error(f"Erro ao gerar resumo: {e}")
            return

    summary = st.session_state.get("summary")
    if summary:
        st.markdown(summary)
        st.divider()

        col_a, col_b = st.columns([1, 1])
        with col_a:
            ouvir = st.button("🔊 Ouvir resumo em áudio", use_container_width=True)
        if ouvir:
            try:
                with st.spinner("Gerando áudio do resumo..."):
                    out = tts.synthesize(summary, out_name=f"resumo_{pdf_id[:8]}")
                st.session_state["summary_audio"] = str(out)
            except Exception as e:
                st.error(f"Erro ao gerar áudio: {e}")

        audio_path = st.session_state.get("summary_audio")
        if audio_path and Path(audio_path).exists():
            audio_bytes = Path(audio_path).read_bytes()
            st.audio(audio_bytes, format="audio/mp3")
            st.download_button(
                "⬇️ Baixar MP3 do resumo",
                data=audio_bytes,
                file_name=f"resumo_{st.session_state.get('pdf_name', 'pdf')}.mp3",
                mime="audio/mp3",
            )


def tab_ask() -> None:
    if "pdf_id" not in st.session_state:
        st.info("📎 Faça upload de um PDF na barra lateral para começar.")
        return

    st.subheader("❓ Pergunte sobre o material")

    modo = st.radio(
        "Como quer perguntar?",
        options=["✍️ Escrever", "🎤 Falar (Whisper)"],
        horizontal=True,
    )

    question: str = ""

    if modo == "✍️ Escrever":
        question = st.text_area(
            "Sua pergunta",
            placeholder="Ex.: Qual a diferença entre algoritmos supervisionados e não supervisionados?",
            height=100,
        )
    else:
        st.caption("Grave sua pergunta. Idioma: português.")
        audio = st.audio_input("🎙️ Grave sua pergunta")
        if audio is not None:
            try:
                with st.spinner("Transcrevendo com Whisper..."):
                    model = get_whisper_model()
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                        tmp.write(audio.getvalue())
                        tmp_path = tmp.name
                    from src import stt
                    question = stt.transcribe(model, tmp_path)
                    Path(tmp_path).unlink(missing_ok=True)
                st.info(f"📝 Transcrição: *{question}*")
            except Exception as e:
                st.error(f"Erro na transcrição: {e}")

    perguntar = st.button("🔍 Perguntar", type="primary", disabled=not question.strip())

    if perguntar and question.strip():
        try:
            embedder = get_embedder()
            collection = st.session_state["collection"]
            with st.spinner("Buscando trechos relevantes..."):
                chunks = vector_store.query(collection, embedder, question, k=4)
            with st.spinner("Gerando resposta com Llama 3.3 70B..."):
                resposta = rag_chain.answer(question, chunks)
            st.session_state["answer"] = resposta
            st.session_state["asked_question"] = question
            st.session_state["used_chunks"] = chunks
            st.session_state.pop("answer_audio", None)
        except Exception as e:
            st.error(f"Erro ao responder: {e}")

    if st.session_state.get("answer"):
        st.divider()
        st.markdown(f"**Pergunta:** {st.session_state['asked_question']}")
        st.markdown("**Resposta:**")
        st.markdown(st.session_state["answer"])

        with st.expander("🔎 Ver trechos usados como contexto"):
            for i, chunk in enumerate(st.session_state.get("used_chunks", []), start=1):
                st.markdown(f"**Trecho {i}**")
                st.text(chunk)

        st.divider()
        if st.button("🔊 Ouvir resposta em áudio"):
            try:
                with st.spinner("Gerando áudio..."):
                    pdf_id = st.session_state["pdf_id"]
                    out = tts.synthesize(
                        st.session_state["answer"],
                        out_name=f"resposta_{pdf_id[:8]}",
                    )
                st.session_state["answer_audio"] = str(out)
            except Exception as e:
                st.error(f"Erro ao gerar áudio: {e}")

        audio_path = st.session_state.get("answer_audio")
        if audio_path and Path(audio_path).exists():
            audio_bytes = Path(audio_path).read_bytes()
            st.audio(audio_bytes, format="audio/mp3")


def main() -> None:
    header()
    if not check_api_key():
        return
    sidebar()

    tab1, tab2 = st.tabs(["📄 Resumo", "❓ Perguntar"])
    with tab1:
        tab_summary()
    with tab2:
        tab_ask()


if __name__ == "__main__":
    main()
