# EduTech Pro

Assistente de estudo para PDFs extensos: resumo automático, leitura em áudio e perguntas/respostas com RAG. Projeto de seminário de IA.

## Funcionalidades

- **Upload de PDF** — apostilas, artigos, capítulos.
- **Resumo automático** via Groq `llama-3.3-70b-versatile` (estratégia map-reduce para PDFs longos).
- **Leitura em áudio** (TTS) do resumo e das respostas, em português brasileiro, via gTTS.
- **RAG** (Retrieval-Augmented Generation) — pergunte sobre o conteúdo, a IA responde citando trechos.
- **Pergunta falada (bônus)** — grave a pergunta em áudio, transcrita localmente pelo `faster-whisper`.

## Stack

| Camada | Ferramenta |
|---|---|
| UI | Streamlit |
| LLM | Groq `llama-3.3-70b-versatile` (free tier) |
| Embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Vector store | ChromaDB (persistente em disco) |
| TTS | gTTS |
| STT | faster-whisper (modelo `base`, local) |
| PDF parser | pypdf |

## Como rodar (Windows)

```powershell
# 1. Criar e ativar venv
python -m venv venv
venv\Scripts\activate

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Configurar chave da Groq (grátis: https://console.groq.com/keys)
copy .env.example .env
# edite .env e cole sua GROQ_API_KEY

# 4. Subir a aplicação
streamlit run app.py
```

A aplicação abre em `http://localhost:8501`.

## Como rodar (Linux/Mac)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # edite com sua GROQ_API_KEY
streamlit run app.py
```

## Estrutura

```
.
├── app.py                  # UI Streamlit
├── requirements.txt
├── .env.example
├── src/
│   ├── pdf_loader.py       # extração e chunking de PDF
│   ├── vector_store.py     # ChromaDB + embeddings
│   ├── rag_chain.py        # pergunta + contexto -> Groq
│   ├── summarizer.py       # resumo map-reduce
│   ├── tts.py              # síntese de voz (gTTS)
│   └── stt.py              # transcrição de voz (Whisper)
└── data/                   # criado em runtime (Chroma + MP3s)
```

## Observações

- O primeiro `streamlit run` baixa o modelo de embeddings (~120 MB) e, se a aba de pergunta falada for usada, o modelo Whisper `base` (~150 MB).
- PDFs são identificados por hash MD5 — subir o mesmo PDF novamente reutiliza a coleção ChromaDB já indexada.
- Áudios e o vector DB ficam em `data/` (ignorado pelo git).
