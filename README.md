# RAG Document Chat

A document question-answering app demonstrating Retrieval-Augmented Generation (RAG) with Python, Streamlit, OpenAI embeddings, and ChromaDB. Upload PDF or TXT files, split text into overlapping chunks, embed each chunk, retrieve the most relevant excerpts, and generate an answer grounded in those excerpts with source citations.

## Features

- Upload PDF and TXT documents (up to 10 MB each).
- Extract PDF text by page and split text into 1,200-character chunks with overlap.
- Generate embeddings with the configurable OpenAI embedding model.
- Store vectors and source metadata in a session-scoped, in-memory Chroma collection.
- Retrieve the most relevant chunks using cosine similarity.
- Answer questions with the OpenAI Responses API and cite retrieved source labels.
- Show retrieved excerpts and API token usage alongside each answer.
- Handle missing API keys, invalid keys, quota/rate limits, connection failures, and API errors.
- Keep the API key in an environment variable; it is never included in the browser UI.

## Architecture

```text
PDF/TXT upload
     ↓
Text extraction (PDF pages / UTF-8 text)
     ↓
Chunking (1,200 chars, 180-char overlap)
     ↓
OpenAI embeddings
     ↓
ChromaDB vector collection (cosine distance)
     ↓
Question embedding → top-k semantic retrieval
     ↓
Retrieved excerpts + question → OpenAI Responses API
     ↓
Grounded answer with source labels
```

## Run locally

Requirements: Python 3.10 or later and an OpenAI API key with API access. API calls may incur charges.

1. Clone the repository and open a terminal in the project folder.
2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and set `OPENAI_API_KEY` to your own key. Change the model names only to models enabled for your API project.
5. Load environment values and start the app:

   ```powershell
   # Windows PowerShell
   Get-Content .env | ForEach-Object { if ($_ -match '^([^#][^=]+)=(.*)$') { Set-Item -Path "Env:$($matches[1])" -Value $matches[2] } }
   streamlit run app.py
   ```

   ```bash
   # macOS/Linux
   set -a; source .env; set +a
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal, usually http://localhost:8501.
7. Upload one or more PDF/TXT files, click **Process uploaded files**, then ask a question.

Never commit `.env` or put a real API key in source code, screenshots, or a public repository. If a key is accidentally exposed, revoke it and create a replacement.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Create a new app in Streamlit Community Cloud and select this repository and `app.py` as the entry point.
3. Add the following in the app's Secrets settings (replace the placeholder with your key):

   ```toml
   OPENAI_API_KEY = "your_real_api_key"
   OPENAI_CHAT_MODEL = "gpt-6-luna"
   OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
   ```

4. Deploy and test with a small non-confidential document.

The vector collection is in memory and is session-specific; uploaded files are not durable storage and may be lost when the app restarts. Do not use confidential documents. Add user authentication, persistent isolated storage, abuse protection, and rate limits before broader public use.

## Retrieval and answer quality

The app uses semantic similarity to select document excerpts. The answer model is instructed to answer from retrieved context and say when it cannot find supporting information. RAG can still miss relevant text or produce inaccurate answers; verify important claims against the cited original page or excerpt.

## Example evaluation checklist

- [ ] Ask a question whose answer is clearly present; confirm the cited source supports it.
- [ ] Ask a question with no answer in the document; confirm the app says it could not find the answer.
- [ ] Upload a second document with overlapping subject matter; check whether retrieval chooses relevant excerpts.
- [ ] Try a scanned/image-only PDF; note that OCR is not included in this starter project.
- [ ] Review the token usage displayed for each response.

## Files

- `app.py` — Streamlit UI, PDF/TXT parsing, chunking, embeddings, vector search, and grounded answer generation.
- `requirements.txt` — Python dependencies.
- `.env.example` — safe environment variable template.
- `.gitignore` — excludes local secrets and environment folders.

## References

- OpenAI Responses API: https://platform.openai.com/docs/api-reference/responses
- OpenAI embeddings guide: https://platform.openai.com/docs/guides/embeddings
- Chroma documentation: https://docs.trychroma.com/
