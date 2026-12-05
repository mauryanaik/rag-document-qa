import html
import os
import re
import time
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_DEFAULT = 10
TIMEOUT_UPLOAD = 120
TIMEOUT_ASK = 90
REFUSAL_TEXT = "I couldn't find this in the uploaded documents."
EXAMPLE_QUESTIONS = [
    "Summarise the main idea of this document.",
    "What are the key terms or definitions?",
    "What method or approach is described?",
]

st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")


def get_error_detail(response: requests.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except Exception:
        pass
    return response.text or f"HTTP error {response.status_code}"


def highlight_text(text: str, question: str | None = None) -> str:
    """Escape passage HTML and highlight question words (4+ letters) with <mark>."""
    if not text:
        return ""
    if not question:
        return html.escape(text)

    words = {w for w in re.findall(r"[A-Za-z]{4,}", question)}
    if not words:
        return html.escape(text)

    pattern = re.compile(
        r"\b(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    parts = []
    last_idx = 0
    for match in pattern.finditer(text):
        if match.start() > last_idx:
            parts.append(html.escape(text[last_idx : match.start()]))
        parts.append(f"<mark>{html.escape(match.group(0))}</mark>")
        last_idx = match.end()
    if last_idx < len(text):
        parts.append(html.escape(text[last_idx:]))
    return "".join(parts)


def render_sources(sources, answer=None, question=None):
    if not sources:
        return
    is_refusal = answer is not None and answer.strip() == REFUSAL_TEXT
    if is_refusal:
        st.caption("No passage in your documents answered this question.")
        expander_title = "Closest passages retrieved (not used for an answer)"
    else:
        expander_title = "Sources"
    with st.expander(expander_title):
        for s in sources:
            num = html.escape(str(s.get("number", "")))
            fname = html.escape(str(s.get("filename") or s.get("doc_id", "Document")))
            start_char = s.get("start")
            end_char = s.get("end")
            if start_char is not None and end_char is not None:
                char_info = f" &middot; characters {html.escape(str(start_char))}–{html.escape(str(end_char))}"
            else:
                char_info = ""
            highlighted_body = highlight_text(s.get("text", ""), question=question)
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-card-header">[{num}] {fname}<span class="source-card-meta">{char_info}</span></div>
                    <div class="source-card-body">{highlighted_body}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_answer_meta(elapsed: float | None, sources: list) -> None:
    parts = []
    if elapsed is not None:
        parts.append(f"Answered in {elapsed:.1f} s")
    n_sources = len(sources)
    unit = "source" if n_sources == 1 else "sources"
    parts.append(f"{n_sources} {unit} used")
    st.caption(" · ".join(parts))


def format_chat_markdown(messages: list) -> str:
    lines = ["# Document Q&A Chat Export", ""]
    for msg in messages:
        if msg.get("role") == "user":
            lines.append(f"## Question\n\n{msg.get('content', '')}\n")
        elif msg.get("role") == "assistant":
            if msg.get("error"):
                lines.append(f"**Error:** {msg['error']}\n")
            elif msg.get("answer") is not None:
                lines.append(f"### Answer\n\n{msg['answer']}\n")
            else:
                note = msg.get("note") or "No answer could be generated."
                lines.append(f"**Note:** {note}\n")
            sources = msg.get("sources") or []
            if sources:
                lines.append("**Sources:**")
                for s in sources:
                    num = s.get("number", "")
                    fname = s.get("filename") or s.get("doc_id", "Document")
                    lines.append(f"- [{num}] {fname}")
                lines.append("")
            lines.append("---\n")
    return "\n".join(lines).strip() + "\n"


# Health check at startup
try:
    health_resp = requests.get(f"{API_URL}/health", timeout=TIMEOUT_DEFAULT)
    if health_resp.status_code != 200 or health_resp.json().get("status") != "ok":
        raise requests.RequestException("Health check returned non-200 or unexpected status")
except Exception:
    st.error(
        "The backend API is not running.\n\n"
        "Please start the backend server first using the following command:\n\n"
        "```bash\n./.venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000\n```"
    )
    st.stop()


# Tasteful local styling (no external fonts, images, or scripts)
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .stCaption, [data-testid="stCaptionContainer"] {
        color: #64748B;
    }
    .doc-card {
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.45rem 0.65rem;
        margin-bottom: 0.35rem;
        background-color: #FFFFFF;
    }
    .doc-card-title {
        font-weight: 600;
        font-size: 0.88rem;
        color: #0F172A;
        word-break: break-word;
    }
    .doc-card-meta {
        font-size: 0.78rem;
        color: #64748B;
    }
    .source-card {
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.6rem;
        background-color: #F8FAFC;
    }
    .source-card-header {
        font-weight: 600;
        font-size: 0.9rem;
        color: #1E3A8A;
        margin-bottom: 0.35rem;
    }
    .source-card-meta {
        font-weight: 400;
        color: #64748B;
        font-size: 0.82rem;
    }
    .source-card-body {
        font-size: 0.88rem;
        line-height: 1.45;
        color: #1E293B;
    }
    .source-card-body mark {
        background-color: #FEF08A;
        color: #0F172A;
        padding: 0 2px;
        border-radius: 3px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------- Session State ----------------
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

if "upload_feedback" not in st.session_state:
    st.session_state.upload_feedback = []

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ---------------- Sidebar ----------------
st.sidebar.title("Document Q&A")

if st.session_state.upload_feedback:
    for f_type, f_msg in st.session_state.upload_feedback:
        if f_type == "success":
            st.sidebar.success(f_msg)
        elif f_type == "info":
            st.sidebar.info(f_msg)
        else:
            st.sidebar.error(f_msg)
    st.session_state.upload_feedback = []

uploaded_files = st.sidebar.file_uploader(
    "Upload documents",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.uploader_key}",
)

if st.sidebar.button("Add documents", use_container_width=True):
    if uploaded_files:
        feedback = []
        with st.spinner("Uploading and processing documents..."):
            for file in uploaded_files:
                try:
                    files = {
                        "file": (
                            file.name,
                            file.getvalue(),
                            file.type or "application/octet-stream",
                        )
                    }
                    res = requests.post(
                        f"{API_URL}/documents", files=files, timeout=TIMEOUT_UPLOAD
                    )
                    if res.status_code == 200:
                        data = res.json()
                        if data.get("duplicate"):
                            feedback.append(("info", f"{file.name}: already uploaded"))
                        else:
                            n_chunks = data.get("n_chunks", 0)
                            feedback.append(
                                ("success", f"{file.name}: uploaded successfully ({n_chunks} chunks)")
                            )
                    else:
                        detail = get_error_detail(res)
                        feedback.append(("error", f"{file.name}: {detail}"))
                except Exception as e:
                    feedback.append(("error", f"{file.name}: upload failed ({e})"))

        st.session_state.upload_feedback = feedback
        st.session_state.uploader_key += 1
        st.rerun()
    else:
        st.sidebar.info("Please select at least one file to upload.")

# Stored documents list
st.sidebar.markdown("---")
st.sidebar.subheader("Stored Documents")

try:
    doc_resp = requests.get(f"{API_URL}/documents", timeout=TIMEOUT_DEFAULT)
    documents = doc_resp.json() if doc_resp.status_code == 200 else []
except Exception as e:
    documents = []
    st.sidebar.error(f"Failed to fetch documents: {e}")

if documents:
    for doc in documents:
        col_info, col_del = st.sidebar.columns([3, 1])
        fname = html.escape(str(doc.get("filename", "Unknown")))
        n_chunks = html.escape(str(doc.get("n_chunks", 0)))
        with col_info:
            st.markdown(
                f"""
                <div class="doc-card">
                    <div class="doc-card-title">{fname}</div>
                    <div class="doc-card-meta">{n_chunks} chunks</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_del:
            if st.button("Delete", key=f"del_{doc.get('id')}"):
                try:
                    del_res = requests.delete(
                        f"{API_URL}/documents/{doc.get('id')}", timeout=TIMEOUT_DEFAULT
                    )
                    if del_res.status_code == 200:
                        st.rerun()
                    else:
                        st.sidebar.error(get_error_detail(del_res))
                except Exception as ex:
                    st.sidebar.error(f"Delete failed: {ex}")
else:
    st.sidebar.caption("No documents stored yet.")

# Multiselect "Ask about" & Rerank checkbox
st.sidebar.markdown("---")
doc_ids = [doc["id"] for doc in documents]
doc_map = {doc["id"]: doc for doc in documents}

selected_doc_ids = st.sidebar.multiselect(
    "Ask about",
    options=doc_ids,
    format_func=lambda d_id: f"{doc_map[d_id].get('filename', d_id)} ({doc_map[d_id].get('n_chunks', 0)} chunks)",
    help="Select specific documents to ask about. Leave empty to search all documents.",
)

rerank_results = st.sidebar.checkbox(
    "Rerank results",
    value=True,
    help="Slower (about 0.3 s) and usually more accurate on papers and reports; less useful on slide decks.",
)

# Conversation actions
st.sidebar.markdown("---")
col_clear, col_export = st.sidebar.columns(2)
with col_clear:
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()
with col_export:
    st.download_button(
        "Download chat",
        data=format_chat_markdown(st.session_state.messages),
        file_name="chat_history.md",
        mime="text/markdown",
        disabled=not st.session_state.messages,
        use_container_width=True,
    )


# ---------------- Main Area ----------------
st.title("Document Q&A")
st.markdown("Upload documents, ask questions, get answers with citations.")
st.caption("Hybrid search (BM25 + embeddings) with optional cross-encoder reranking")

has_documents = len(documents) > 0
pending_prompt = st.session_state.pending_prompt
st.session_state.pending_prompt = None

if not has_documents:
    st.info("Upload a document in the sidebar to get started.")
elif not st.session_state.messages and not pending_prompt:
    st.markdown("**Try an example question:**")
    ex_cols = st.columns(len(EXAMPLE_QUESTIONS))
    for idx, (col, q_text) in enumerate(zip(ex_cols, EXAMPLE_QUESTIONS)):
        with col:
            if st.button(q_text, key=f"example_q_{idx}", use_container_width=True):
                st.session_state.pending_prompt = q_text
                st.rerun()

# Render chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    elif msg["role"] == "assistant":
        with st.chat_message("assistant"):
            if msg.get("error"):
                st.error(msg["error"])
            elif msg.get("answer") is not None:
                st.markdown(msg["answer"])
                render_answer_meta(msg.get("elapsed"), msg.get("sources", []))
                render_sources(
                    msg.get("sources", []),
                    answer=msg["answer"],
                    question=msg.get("question"),
                )
            else:
                note = msg.get("note") or "No answer could be generated."
                st.warning(
                    f"{note}\n\nHere are the most relevant passages from your documents:"
                )
                render_answer_meta(msg.get("elapsed"), msg.get("sources", []))
                render_sources(
                    msg.get("sources", []),
                    question=msg.get("question"),
                )

chat_prompt = st.chat_input(
    "Ask a question about your documents...", disabled=not has_documents
)
prompt = pending_prompt or chat_prompt

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        payload = {"question": prompt, "rerank": rerank_results}
        if selected_doc_ids:
            payload["doc_ids"] = selected_doc_ids

        try:
            with st.status("Searching your documents...", expanded=True) as status:
                st.write("Searching your documents")
                if rerank_results:
                    st.write("Reranking results")
                st.write("Writing the answer")
                t0 = time.perf_counter()
                resp = requests.post(
                    f"{API_URL}/ask", json=payload, timeout=TIMEOUT_ASK
                )
                elapsed = time.perf_counter() - t0
                status.update(
                    label=f"Answered in {elapsed:.1f} s",
                    state="complete",
                    expanded=False,
                )

            if resp.status_code == 200:
                data = resp.json()
                answer = data.get("answer")
                sources = data.get("sources", [])
                note = data.get("note")

                if answer is not None:
                    st.markdown(answer)
                    render_answer_meta(elapsed, sources)
                    render_sources(sources, answer=answer, question=prompt)
                else:
                    note_text = note or "No answer could be generated."
                    st.warning(
                        f"{note_text}\n\nHere are the most relevant passages from your documents:"
                    )
                    render_answer_meta(elapsed, sources)
                    render_sources(sources, question=prompt)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "question": prompt,
                        "answer": answer,
                        "sources": sources,
                        "note": note,
                        "elapsed": elapsed,
                    }
                )
            else:
                detail = get_error_detail(resp)
                st.error(detail)
                st.session_state.messages.append(
                    {"role": "assistant", "error": detail}
                )
        except Exception as e:
            err_text = f"Request error: {e}"
            st.error(err_text)
            st.session_state.messages.append(
                {"role": "assistant", "error": err_text}
            )
