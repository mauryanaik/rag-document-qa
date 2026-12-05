import os
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_DEFAULT = 10
TIMEOUT_UPLOAD = 120
TIMEOUT_ASK = 90

st.set_page_config(page_title="Document Q&A", layout="wide")


def get_error_detail(response: requests.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except Exception:
        pass
    return response.text or f"HTTP error {response.status_code}"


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


REFUSAL_TEXT = "I couldn't find this in the uploaded documents."


def render_sources(sources, answer=None):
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
            num = s.get("number", "")
            fname = s.get("filename") or s.get("doc_id", "Document")
            start_char = s.get("start")
            end_char = s.get("end")
            if start_char is not None and end_char is not None:
                char_info = f" (characters {start_char}-{end_char})"
            else:
                char_info = ""
            st.markdown(f"**[{num}] {fname}{char_info}**")
            st.caption(s.get("text", ""))


# ---------------- Sidebar ----------------
st.sidebar.title("Document Q&A")

# Initialize session state keys
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

if "upload_feedback" not in st.session_state:
    st.session_state.upload_feedback = []

# Display feedback from recent uploads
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

if st.sidebar.button("Add documents"):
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
        with col_info:
            st.markdown(f"**{doc.get('filename', 'Unknown')}**  \n`{doc.get('n_chunks', 0)} chunks`")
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

# Multiselect "Ask about"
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


# ---------------- Main Area ----------------
has_documents = len(documents) > 0
if not has_documents:
    st.info("Upload a document in the sidebar to get started.")

if "messages" not in st.session_state:
    st.session_state.messages = []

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
                render_sources(msg.get("sources", []), answer=msg["answer"])
            else:
                note = msg.get("note") or "No answer could be generated."
                st.warning(
                    f"{note}\n\nHere are the most relevant passages from your documents:"
                )
                render_sources(msg.get("sources", []))

prompt = st.chat_input(
    "Ask a question about your documents...", disabled=not has_documents
)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        payload = {"question": prompt, "rerank": rerank_results}
        if selected_doc_ids:
            payload["doc_ids"] = selected_doc_ids

        try:
            with st.spinner("Generating answer..."):
                resp = requests.post(
                    f"{API_URL}/ask", json=payload, timeout=TIMEOUT_ASK
                )
            if resp.status_code == 200:
                data = resp.json()
                answer = data.get("answer")
                sources = data.get("sources", [])
                note = data.get("note")

                if answer is not None:
                    st.markdown(answer)
                    render_sources(sources, answer=answer)
                else:
                    note_text = note or "No answer could be generated."
                    st.warning(
                        f"{note_text}\n\nHere are the most relevant passages from your documents:"
                    )
                    render_sources(sources)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "answer": answer,
                        "sources": sources,
                        "note": note,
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

