import hashlib
import os
import re
import uuid
from io import BytesIO

import chromadb
import streamlit as st
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI, RateLimitError
from pypdf import PdfReader

load_dotenv()
st.set_page_config(page_title="Chat With Your Documents", page_icon="📚", layout="wide")

CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_OUTPUT_TOKENS = 1200


def get_client():
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    return OpenAI(api_key=api_key, timeout=60.0, max_retries=1)


def ensure_store():
    if "chroma_client" not in st.session_state:
        client = chromadb.EphemeralClient()
        name = "docs_" + uuid.uuid4().hex[:20]
        collection = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
        st.session_state.chroma_client = client
        st.session_state.collection_name = name
        st.session_state.collection = collection
        st.session_state.processed_files = set()
        st.session_state.chat_history = []


def extract_pages(upload):
    raw = upload.getvalue()
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"{upload.name} is over the 10 MB limit.")
    if upload.name.lower().endswith(".pdf"):
        reader = PdfReader(BytesIO(raw))
        pages = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((page_number, text))
        return raw, pages
    decoded = raw.decode("utf-8", errors="replace")
    return raw, [(None, decoded)]


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    chunks = []
    start = 0
    while start < len(normalized):
        end = min(start + size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


def process_uploads(uploads, client):
    collection = st.session_state.collection
    new_chunks = []
    new_ids = []
    new_metadata = []
    file_hashes = []

    for upload in uploads:
        try:
            raw, pages = extract_pages(upload)
        except Exception as exc:
            st.error(f"Could not read {upload.name}: {exc}")
            continue
        file_hash = hashlib.sha256(raw).hexdigest()
        if file_hash in st.session_state.processed_files:
            continue
        file_hashes.append(file_hash)
        for page_number, page_text in pages:
            for chunk_index, chunk in enumerate(split_text(page_text)):
                chunk_id = hashlib.sha256(f"{file_hash}:{page_number}:{chunk_index}".encode()).hexdigest()
                new_ids.append(chunk_id)
                new_chunks.append(chunk)
                new_metadata.append({
                    "source": upload.name,
                    "page": page_number or 0,
                    "chunk": chunk_index + 1,
                })

    if not new_chunks:
        for file_hash in file_hashes:
            st.session_state.processed_files.add(file_hash)
        return 0

    try:
        with st.spinner(f"Embedding {len(new_chunks)} text chunks…"):
            embeddings = []
            for start in range(0, len(new_chunks), 64):
                batch = new_chunks[start:start + 64]
                result = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
                embeddings.extend(item.embedding for item in result.data)
            collection.upsert(ids=new_ids, documents=new_chunks, metadatas=new_metadata, embeddings=embeddings)
        for file_hash in file_hashes:
            st.session_state.processed_files.add(file_hash)
        return len(new_chunks)
    except (AuthenticationError, RateLimitError, APIConnectionError, APIStatusError):
        raise


def retrieve(question, client, top_k):
    query_embedding = client.embeddings.create(model=EMBEDDING_MODEL, input=[question]).data[0].embedding
    result = st.session_state.collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, st.session_state.collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    sources = []
    for index, (document, metadata) in enumerate(zip(documents, metadatas), start=1):
        page = metadata.get("page", 0)
        location = f"page {page}" if page else f"chunk {metadata.get('chunk', '?')}"
        sources.append({
            "label": index,
            "text": document,
            "source": metadata.get("source", "Unknown file"),
            "location": location,
            "distance": distances[index - 1] if index - 1 < len(distances) else None,
        })
    return sources


def answer_question(question, sources, client):
    context = "\n\n".join(
        f"[Source {item['label']}: {item['source']}, {item['location']}]\n{item['text']}"
        for item in sources
    )
    instructions = (
        "You answer questions using only the supplied document excerpts. "
        "If the excerpts do not contain the answer, say you could not find it in the uploaded documents. "
        "Do not invent facts. Add source markers such as [Source 1] next to claims, and keep the answer clear."
    )
    recent_turns = st.session_state.chat_history[-6:]
    input_items = list(recent_turns)
    input_items.append({
        "role": "user",
        "content": f"Question: {question}\n\nRetrieved document excerpts:\n{context}",
    })
    response = client.responses.create(
        model=CHAT_MODEL,
        instructions=instructions,
        input=input_items,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        store=False,
    )
    return response.output_text or "I could not generate an answer from the retrieved excerpts.", response.usage


ensure_store()
client = get_client()

st.title("📚 Chat With Your Documents")
st.caption("Upload PDFs or text files, then ask questions grounded in their contents.")

with st.sidebar:
    st.header("Document settings")
    uploads = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Files are processed for this session only. Each file must be 10 MB or smaller.",
    )
    top_k = st.slider("Retrieved chunks per question", min_value=1, max_value=8, value=4)
    st.caption(f"Chat model: `{CHAT_MODEL}`")
    st.caption(f"Embedding model: `{EMBEDDING_MODEL}`")

    if st.button("Process uploaded files", type="primary", use_container_width=True, disabled=not uploads):
        if client is None:
            st.error("Add OPENAI_API_KEY to your local .env file and restart the app.")
        else:
            try:
                count = process_uploads(uploads, client)
                if count:
                    st.success(f"Added {count} text chunks to the vector database.")
                else:
                    st.info("No new text chunks found. The files may be empty or already processed.")
            except AuthenticationError:
                st.error("The API key was rejected. Check OPENAI_API_KEY.")
            except RateLimitError:
                st.error("API quota or rate limit reached. Check your API project usage and try again.")
            except APIConnectionError:
                st.error("Could not connect to the API. Check your connection and retry.")
            except APIStatusError as exc:
                st.error(f"The API returned HTTP {exc.status_code}. Check model access and API settings.")

    chunk_count = st.session_state.collection.count()
    st.metric("Indexed chunks", chunk_count)
    if st.button("Clear documents and chat", use_container_width=True):
        st.session_state.chroma_client.delete_collection(st.session_state.collection_name)
        st.session_state.pop("chroma_client", None)
        st.session_state.pop("collection", None)
        st.session_state.pop("collection_name", None)
        st.session_state.pop("processed_files", None)
        st.session_state.pop("chat_history", None)
        st.rerun()
    st.divider()
    st.caption("Your OpenAI key remains on the server. API usage may incur charges. Do not upload confidential documents.")

if client is None:
    st.warning("Set OPENAI_API_KEY in your `.env` file before processing documents or asking questions.")
elif st.session_state.collection.count() == 0:
    st.info("Upload one or more documents in the sidebar and click **Process uploaded files** to get started.")

for item in st.session_state.chat_history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])

question = st.chat_input("Ask a question about your uploaded documents…", disabled=(client is None or st.session_state.collection.count() == 0))
if question:
    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    if client is None:
        st.error("Add OPENAI_API_KEY to the environment first.")
    else:
        try:
            with st.chat_message("assistant"):
                with st.spinner("Searching the documents and writing an answer…"):
                    sources = retrieve(question, client, top_k)
                    answer, usage = answer_question(question, sources, client)
                st.markdown(answer)
                with st.expander("Retrieved sources"):
                    for source in sources:
                        place = f", {source['location']}" if source["location"] else ""
                        st.markdown(f"**[{source['label']}] {source['source']}{place}**")
                        st.write(source["text"])
                if usage:
                    st.caption(f"Tokens · input {usage.input_tokens} · output {usage.output_tokens} · total {usage.total_tokens}")
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
        except AuthenticationError:
            st.error("The API key was rejected. Check OPENAI_API_KEY.")
        except RateLimitError:
            st.error("API quota or rate limit reached. Check your API project usage and try again.")
        except APIConnectionError:
            st.error("Could not connect to the API. Check your connection and retry.")
        except APIStatusError as exc:
            st.error(f"The API returned HTTP {exc.status_code}. Check the selected model and API settings.")
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
