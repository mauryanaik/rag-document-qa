import pytest
import llm
import config


@pytest.fixture(autouse=True)
def isolate_llm(monkeypatch):
    def _no_op_load_dotenv(*args, **kwargs):
        return False

    def _fail_real_client(*args, **kwargs):
        raise AssertionError("real LLM client created in a test")

    llm._clients.clear()
    monkeypatch.setattr(llm, "load_dotenv", _no_op_load_dotenv)
    monkeypatch.setattr(llm, "_clients", {})
    monkeypatch.setattr(llm.genai, "Client", _fail_real_client)
    monkeypatch.setattr(llm, "Groq", _fail_real_client)


class FakeGeminiResponse:
    def __init__(self, text="gemini answer"):
        self.text = text


class FakeGeminiModels:
    def __init__(self, mode="ok"):
        self.mode = mode
        self.calls = 0

    def generate_content(self, model, contents, config=None):
        self.calls += 1
        if self.mode == "503":
            raise Exception("503 Service Unavailable")
        elif self.mode == "auth":
            raise Exception("403 PERMISSION_DENIED: API key invalid")
        return FakeGeminiResponse(f"gemini:{model}")


class FakeGeminiClient:
    def __init__(self, mode="ok"):
        self.models = FakeGeminiModels(mode)


class FakeGroqChoice:
    def __init__(self, content="groq answer"):
        self.message = type("Msg", (), {"content": content})()


class FakeGroqResponse:
    def __init__(self, content="groq answer"):
        self.choices = [FakeGroqChoice(content)]


class FakeGroqCompletions:
    def __init__(self, mode="ok"):
        self.mode = mode
        self.calls = 0

    def create(self, model, messages, temperature=0):
        self.calls += 1
        if self.mode == "503":
            raise Exception("503 Service Unavailable")
        elif self.mode == "auth":
            raise Exception("401 Unauthorized: invalid api key")
        return FakeGroqResponse(f"groq:{model}")


class FakeGroqChat:
    def __init__(self, mode="ok"):
        self.completions = FakeGroqCompletions(mode)


class FakeGroqClient:
    def __init__(self, mode="ok"):
        self.chat = FakeGroqChat(mode)


def test_fallback_to_groq_on_gemini_503(monkeypatch, capsys):
    """(a) all Gemini entries fail with a 503 and Groq answers,
    so generate returns the Groq text and the fallback line is printed."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)

    fake_gemini = FakeGeminiClient(mode="503")
    fake_groq = FakeGroqClient(mode="ok")
    monkeypatch.setattr(llm, "_clients", {"gemini": fake_gemini, "groq": fake_groq})

    ans = llm.generate("Say hello")
    assert ans == f"groq:{config.GROQ_MODELS[0]}"

    out, _ = capsys.readouterr()
    expected_fallback = f"[llm] answered using fallback groq:{config.GROQ_MODELS[0]}"
    assert expected_fallback in out


def test_groq_skipped_when_key_missing_raises_busy(monkeypatch):
    """(b) GROQ_API_KEY missing, so Groq entries are skipped
    and the 'busy or unavailable' RuntimeError is raised when Gemini fails."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)

    fake_gemini = FakeGeminiClient(mode="503")
    monkeypatch.setattr(llm, "_clients", {"gemini": fake_gemini})

    with pytest.raises(RuntimeError, match="The language model is busy or unavailable right now"):
        llm.generate("Say hello")


def test_fallback_to_groq_on_gemini_auth_error(monkeypatch, capsys):
    """(c) Gemini raises an auth error and Groq answers, so the result comes from Groq."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)

    fake_gemini = FakeGeminiClient(mode="auth")
    fake_groq = FakeGroqClient(mode="ok")
    monkeypatch.setattr(llm, "_clients", {"gemini": fake_gemini, "groq": fake_groq})

    ans = llm.generate("Say hello")
    assert ans == f"groq:{config.GROQ_MODELS[0]}"

    # Gemini should have stopped after the very first auth error (calls == 1), skipping other Gemini models
    assert fake_gemini.models.calls == 1

    out, _ = capsys.readouterr()
    expected_fallback = f"[llm] answered using fallback groq:{config.GROQ_MODELS[0]}"
    assert expected_fallback in out


def test_only_auth_error_raises_key_rejected(monkeypatch):
    """(d) only an auth error occurs and nothing else answers,
    so the 'API key rejected' RuntimeError is raised."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)

    fake_gemini = FakeGeminiClient(mode="auth")
    monkeypatch.setattr(llm, "_clients", {"gemini": fake_gemini})

    with pytest.raises(RuntimeError, match=r"API key rejected for gemini\. Check it in \.env\."):
        llm.generate("Say hello")
