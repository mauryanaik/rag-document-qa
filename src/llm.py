import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq

src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import config

_clients = {}


def get_client(provider="gemini"):
    global _clients
    if provider not in _clients:
        load_dotenv()
        if provider == "gemini":
            api_key = os.environ.get("GEMINI_API_KEY")
            _clients["gemini"] = genai.Client(api_key=api_key)
        elif provider == "groq":
            api_key = os.environ.get("GROQ_API_KEY")
            _clients["groq"] = Groq(api_key=api_key)
        else:
            raise ValueError(f"Unknown provider: {provider}")
    return _clients[provider]


def generate(prompt: str) -> str:
    load_dotenv()

    rejected_providers = set()
    rejected_order = []

    for idx, (provider, model) in enumerate(config.LLM_CHAIN):
        if provider in rejected_providers:
            continue

        if provider == "gemini" and not os.environ.get("GEMINI_API_KEY", "").strip():
            continue
        if provider == "groq" and not os.environ.get("GROQ_API_KEY", "").strip():
            continue

        for attempt in range(2):
            try:
                client = get_client(provider)
                if provider == "gemini":
                    resp = client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=types.GenerateContentConfig(temperature=0),
                    )
                    text = resp.text or ""
                elif provider == "groq":
                    resp = client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0,
                    )
                    text = ""
                    if resp and resp.choices:
                        text = resp.choices[0].message.content or ""
                else:
                    text = ""

                if idx > 0:
                    print(f"[llm] answered using fallback {provider}:{model}")
                return text

            except Exception as e:
                err_msg = f"{type(e).__name__} {getattr(e, 'status_code', '')} {getattr(e, 'code', '')} {getattr(e, 'message', '')} {str(e)}"
                err_lower = err_msg.lower()

                is_auth = any(
                    k in err_lower
                    for k in (
                        "401",
                        "403",
                        "permission_denied",
                        "unauthenticated",
                        "invalid api key",
                        "api key",
                        "api_key",
                    )
                )
                if is_auth:
                    if provider not in rejected_providers:
                        rejected_providers.add(provider)
                        rejected_order.append(provider)
                    break

                is_busy = any(
                    k in err_lower
                    for k in (
                        "429",
                        "500",
                        "503",
                        "unavailable",
                        "resource_exhausted",
                        "rate limit",
                        "rate_limit",
                        "timeout",
                    )
                )
                if is_busy:
                    if attempt == 0:
                        time.sleep(2)
                        continue
                    else:
                        break
                else:
                    break

    if rejected_order:
        raise RuntimeError(f"API key rejected for {rejected_order[0]}. Check it in .env.")
    raise RuntimeError("The language model is busy or unavailable right now. Please try again in a minute.")
