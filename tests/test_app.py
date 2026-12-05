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
    # Deduplicate by identity while preserving order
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
