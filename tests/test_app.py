from pathlib import Path
import requests
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "src" / "app.py"


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


def _mock_get(url, timeout=10):
    if url.endswith("/health"):
        return FakeResponse(200, {"status": "ok"})
    if url.endswith("/documents"):
        return FakeResponse(
            200,
            [{"id": "doc1", "filename": "notes.txt", "n_chunks": 2}],
        )
    return FakeResponse(404, {"detail": "Not found"})


def _collect_expanders(at):
    expanders = list(at.expander)
    for msg in at.chat_message:
        expanders.extend(msg.expander)
    seen = set()
    unique = []
    for exp in expanders:
        if id(exp) not in seen:
            seen.add(id(exp))
            unique.append(exp)
    return unique


def _collect_captions(at):
    captions = list(at.caption)
    for exp in _collect_expanders(at):
        captions.extend(exp.caption)
    for msg in at.chat_message:
        captions.extend(msg.caption)
    return [c.value for c in captions]


def _collect_markdown(at):
    items = [m.value for m in at.markdown]
    for exp in _collect_expanders(at):
        items.extend(m.value for m in exp.markdown)
    for msg in at.chat_message:
        items.extend(m.value for m in msg.markdown)
    return items


def _collect_warnings(at):
    items = [w.value for w in at.warning]
    for msg in at.chat_message:
        items.extend(w.value for w in msg.warning)
    return items


def test_app_normal_answer_shows_sources_expander(monkeypatch):
    def fake_post(url, json=None, files=None, timeout=10):
        return FakeResponse(
            200,
            {
                "answer": "Tokenization splits text into smaller units [1].",
                "sources": [
                    {
                        "number": 1,
                        "doc_id": "doc1",
                        "filename": "notes.txt",
                        "start": 0,
                        "end": 55,
                        "text": "Tokenization splits text into words or subword units.",
                    }
                ],
                "note": None,
            },
        )

    monkeypatch.setattr(requests, "get", _mock_get)
    monkeypatch.setattr(requests, "post", fake_post)

    at = AppTest.from_file(str(APP_PATH)).run()
    assert not at.exception
    assert len(at.chat_input) == 1

    at.chat_input[0].set_value("What is tokenization?").run()
    assert not at.exception

    labels = [exp.label for exp in _collect_expanders(at)]
    assert "Sources" in labels
    assert "Closest passages retrieved (not used for an answer)" not in labels


def test_app_refusal_shows_closest_passages_expander(monkeypatch):
    def fake_post(url, json=None, files=None, timeout=10):
        return FakeResponse(
            200,
            {
                "answer": "  I couldn't find this in the uploaded documents.  ",
                "sources": [
                    {
                        "number": 1,
                        "doc_id": "doc1",
                        "filename": "notes.txt",
                        "start": 0,
                        "end": 55,
                        "text": "Tokenization splits text into words or subword units.",
                    }
                ],
                "note": None,
            },
        )

    monkeypatch.setattr(requests, "get", _mock_get)
    monkeypatch.setattr(requests, "post", fake_post)

    at = AppTest.from_file(str(APP_PATH)).run()
    assert not at.exception
    assert len(at.chat_input) == 1

    at.chat_input[0].set_value("What is the boiling point of mercury?").run()
    assert not at.exception

    labels = [exp.label for exp in _collect_expanders(at)]
    assert "Closest passages retrieved (not used for an answer)" in labels
    assert "Sources" not in labels
    assert "No passage in your documents answered this question." in _collect_captions(at)


def test_app_empty_state_example_buttons(monkeypatch):
    def fake_post(url, json=None, files=None, timeout=10):
        return FakeResponse(
            200,
            {
                "answer": "The document summarises retrieval pipelines [1].",
                "sources": [
                    {
                        "number": 1,
                        "doc_id": "doc1",
                        "filename": "notes.txt",
                        "start": 0,
                        "end": 40,
                        "text": "Overview of retrieval pipelines.",
                    }
                ],
                "note": None,
            },
        )

    monkeypatch.setattr(requests, "get", _mock_get)
    monkeypatch.setattr(requests, "post", fake_post)

    at = AppTest.from_file(str(APP_PATH)).run()
    assert not at.exception

    expected_examples = [
        "Summarise the main idea of this document.",
        "What are the key terms or definitions?",
        "What method or approach is described?",
    ]
    button_labels = [b.label for b in at.button]
    for q in expected_examples:
        assert q in button_labels

    # Clicking an example button submits the question and displays the answer
    first_example_btn = next(b for b in at.button if b.label == expected_examples[0])
    first_example_btn.click().run()
    assert not at.exception
    assert any(
        "The document summarises retrieval pipelines [1]." in text
        for text in _collect_markdown(at)
    )


def test_app_clear_chat_empties_conversation(monkeypatch):
    def fake_post(url, json=None, files=None, timeout=10):
        return FakeResponse(
            200,
            {
                "answer": "Vector databases store embeddings [1].",
                "sources": [
                    {
                        "number": 1,
                        "doc_id": "doc1",
                        "filename": "notes.txt",
                        "start": 0,
                        "end": 35,
                        "text": "Vector databases store embeddings.",
                    }
                ],
                "note": None,
            },
        )

    monkeypatch.setattr(requests, "get", _mock_get)
    monkeypatch.setattr(requests, "post", fake_post)

    at = AppTest.from_file(str(APP_PATH)).run()
    at.chat_input[0].set_value("What do vector databases store?").run()
    assert len(at.session_state["messages"]) == 2

    clear_btn = next(b for b in at.sidebar.button if b.label == "Clear chat")
    clear_btn.click().run()
    assert not at.exception
    assert at.session_state["messages"] == []
    assert any(b.label == "Summarise the main idea of this document." for b in at.button)


def test_app_escapes_script_tag_in_source_passage(monkeypatch):
    def fake_post(url, json=None, files=None, timeout=10):
        return FakeResponse(
            200,
            {
                "answer": "Avoid raw script tags [1].",
                "sources": [
                    {
                        "number": 1,
                        "doc_id": "doc1",
                        "filename": "notes.txt",
                        "start": 0,
                        "end": 45,
                        "text": "Unsafe <script>alert('xss')</script> snippet.",
                    }
                ],
                "note": None,
            },
        )

    monkeypatch.setattr(requests, "get", _mock_get)
    monkeypatch.setattr(requests, "post", fake_post)

    at = AppTest.from_file(str(APP_PATH)).run()
    at.chat_input[0].set_value("What happens with script tags?").run()
    assert not at.exception

    source_markdowns = []
    for exp in _collect_expanders(at):
        source_markdowns.extend(m.value for m in exp.markdown)
    combined = "\n".join(source_markdowns)

    assert "<script>" not in combined
    assert "</script>" not in combined
    assert "&lt;" in combined and "&gt;" in combined


def test_app_answer_null_fallback_shows_warning_and_passages(monkeypatch):
    def fake_post(url, json=None, files=None, timeout=10):
        return FakeResponse(
            200,
            {
                "answer": None,
                "sources": [
                    {
                        "number": 1,
                        "doc_id": "doc1",
                        "filename": "notes.txt",
                        "start": 10,
                        "end": 60,
                        "text": "BM25 scores exact term matches across documents.",
                    }
                ],
                "note": "All models overloaded, try again shortly",
            },
        )

    monkeypatch.setattr(requests, "get", _mock_get)
    monkeypatch.setattr(requests, "post", fake_post)

    at = AppTest.from_file(str(APP_PATH)).run()
    at.chat_input[0].set_value("How does BM25 work?").run()
    assert not at.exception

    warnings = _collect_warnings(at)
    assert any(
        "All models overloaded, try again shortly" in w
        and "Here are the most relevant passages from your documents:" in w
        for w in warnings
    )
    assert "Sources" in [exp.label for exp in _collect_expanders(at)]
    source_markdowns = "\n".join(
        m.value for exp in _collect_expanders(at) for m in exp.markdown
    )
    assert "BM25 scores exact term matches across documents." in source_markdowns
