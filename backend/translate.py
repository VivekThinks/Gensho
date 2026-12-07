"""Translate Korean speech bubbles to English with the Gemini API.

All bubbles from one page are sent in a single request, in reading order, so the
model can use neighbouring bubbles for tone, pronouns and who is speaking.

The provider is kept behind translate_bubbles(), so swapping Gemini for Claude
or OpenAI later only means rewriting _call_model().
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

# Reads backend/.env no matter where the server was started from
load_dotenv(Path(__file__).parent / ".env")

# GEMINI_MODEL in backend/.env can be one model or several separated by commas,
# e.g. GEMINI_MODEL=gemini-3.6-flash,gemini-3.7-flash,gemini-3.8-flash
# When one is overloaded (503) or rate limited (429), the next attempt uses the
# next model in the list.
DEFAULT_MODELS = "gemini-3.6-flash,gemini-3.7-flash,gemini-3.8-flash"
DEFAULT_CLAUDE_MODEL = "claude-haiku-5-5"
MAX_ATTEMPTS = 3

# Give up on a model that hasn't answered in this many seconds and try the next
TIMEOUT_SECONDS = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "25"))

# How hard the model "thinks" before answering. Lower is faster. LOW, MEDIUM or
# HIGH (set THINKING_LEVEL=OFF in backend/.env to not send this setting at all)
THINKING_LEVEL = os.getenv("THINKING_LEVEL", "LOW").upper()

_executor = ThreadPoolExecutor(max_workers=8)

GLOSSARY_PATH = Path(__file__).parent / "glossary.json"

SYSTEM_PROMPT = """You translate Korean manhwa dialogue into natural English.

You will receive the speech bubbles from one page as a JSON list, in reading
order. You may also get series context and glossary hints. Use the other bubbles
and the context to decide tone, pronouns, and who is speaking.

Rules:
- Dialogue is casual spoken Korean full of slang and idioms. Pick the sense that
  fits the scene and the series, not the first dictionary meaning.
- Korean drops subjects and pronouns, but natural English needs them. Work out
  who is speaking and who is addressed from the scene, the other bubbles and the
  image, then use "I", "you", "he", "she", "we" or "they" the way a fluent
  English speaker would. Statements about oneself ("그럴 수 없어", "갈게") are
  usually "I"; questions and commands are usually "you". Only leave the pronoun
  out when English would sound natural without it (short commands like "Get out.").
  Never turn a sentence into something with no subject at all just because
  the Korean had none. When it is truly unclear, pick the most likely reading
  and keep the sentence natural.
- If an image of the page is attached, use it to see who is speaking and who is
  being addressed (a bubble's tail points at its speaker). Never describe the image.
- Keep the speaker's attitude: commands stay commands, insults stay insults.
- Translate meaning and tone, not word for word.
- Keep each translation short enough to fit in a speech bubble.
- Do not add notes, explanations, or quotation marks.
- Every bubble that contains Korean words gets a translation, including insults,
  profanity and one-word shouts (e.g. "새끼야!" is something like "You bastard!").
  Keep the intensity; never leave a real bubble empty.
- Use an empty string only if a bubble is not real Korean text (OCR noise).
- Items marked "kind": "art" are text found on the artwork, outside any speech
  bubble. If it is narration, a caption, a location/time card, a title, a thought,
  or a sign that matters for understanding the story, translate it. If it is a
  sentence, a shout or insult someone says, or any readable words (even when the
  speech bubble around them is jagged or irregular), translate it. Use an empty
  string for every sound effect, even big stylised ones (후웅, 콰, 쾅, 휙, 퍽, 탁 and
  similar), and for OCR noise. Never translate sound effects. Use these items as context for the dialogue too.

Return only JSON: a list with one object per input bubble, like
[{"id": 1, "translation": "..."}]"""


class TranslationError(Exception):
    """Raised when translation can't be completed. The message is user-friendly."""


def _load_glossary() -> dict[str, str]:
    """Read glossary.json ({korean term: hint}). Missing or broken file = empty."""
    try:
        return json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def build_prompt(bubbles: list[dict], series: dict | None = None) -> str:
    """Assemble series context, matching glossary hints, and the bubbles.

    `series` is a profile from db.get_series() (summary, tone, characters,
    glossary). Without one, the SERIES_CONTEXT line in .env is used instead.
    """
    parts = []
    series = series or {}

    if series.get("summary") or series.get("tone"):
        parts.append(
            f"Series: {series.get('name', '')}. {series.get('summary', '')} "
            f"Dialogue tone: {series.get('tone', '')}".strip()
        )
    else:
        context = os.getenv("SERIES_CONTEXT", "").strip()
        if context:
            parts.append(f"Series context: {context}")

    if series.get("characters"):
        lines = "\n".join(f"- {n}: {d}" for n, d in series["characters"].items())
        parts.append(f"Characters:\n{lines}")

    # Series glossary wins over the global glossary.json. Only terms that
    # actually appear on this page are included, to keep the prompt short.
    page_text = " ".join(b["text"] for b in bubbles)
    glossary = {**_load_glossary(), **series.get("glossary", {})}
    hints = {k: v for k, v in glossary.items() if k in page_text}
    if hints:
        lines = "\n".join(f"- {term}: {hint}" for term, hint in hints.items())
        parts.append(f"Glossary hints (use when they fit the scene):\n{lines}")

    bubble_json = json.dumps(
        [
            {"id": b["id"], "text": b["text"], **({"kind": "art"} if b.get("art") else {})}
            for b in bubbles
        ],
        ensure_ascii=False
    )
    parts.append(f"Bubbles:\n{bubble_json}")
    return "\n\n".join(parts)


def _image_bytes(image: Image.Image) -> bytes:
    """Shrink the page and encode it as JPEG so the upload stays small and fast."""
    small = image.convert("RGB")
    small.thumbnail((1024, 4096))
    buffer = BytesIO()
    small.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def provider() -> str:
    """Which AI service to use: PROVIDER=gemini or PROVIDER=claude in backend/.env.

    If PROVIDER isn't set, it uses whichever API key you have (Claude first).
    """
    choice = os.getenv("PROVIDER", "").strip().lower()
    if choice in ("gemini", "claude"):
        return choice
    if os.getenv("ANTHROPIC_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        return "claude"
    return "gemini"


def _model_list() -> list[str]:
    if provider() == "claude":
        raw = os.getenv("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
    else:
        raw = os.getenv("GEMINI_MODEL", DEFAULT_MODELS)
    return [name.strip() for name in raw.split(",") if name.strip()]


def _call_claude(payload: str, image: Image.Image | None, model: str) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise TranslationError("ANTHROPIC_API_KEY is missing. Add it to backend/.env")

    import base64

    import anthropic  # pip install anthropic

    client = anthropic.Anthropic(api_key=api_key)
    content: list = []
    if image is not None and os.getenv("SEND_IMAGE", "1") != "0":
        data = base64.standard_b64encode(_image_bytes(image)).decode()
        content.append(
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}
        )
    content.append({"type": "text", "text": payload})

    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def _call_model(
    payload: str, image: Image.Image | None = None, model: str = ""
) -> str:
    """Send the prompt to the chosen AI service and return the raw text of its reply."""
    model = model or _model_list()[0]
    if provider() == "claude":
        return _call_claude(payload, image, model)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise TranslationError("GEMINI_API_KEY is missing. Add it to backend/.env")

    # Imported here so the rest of the app works even if the library is missing
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    # Send the page image too, unless SEND_IMAGE=0 is set in backend/.env
    contents: list | str = payload
    if image is not None and os.getenv("SEND_IMAGE", "1") != "0":
        page = types.Part.from_bytes(data=_image_bytes(image), mime_type="image/jpeg")
        contents = [page, payload]

    # No temperature/top_p/top_k: Gemini 3.6+ models reject those settings
    config = {
        "system_instruction": SYSTEM_PROMPT,
        "response_mime_type": "application/json",
        "max_output_tokens": 8192,  # caps the worst case if the model over-thinks
    }
    if THINKING_LEVEL != "OFF":
        config["thinking_config"] = types.ThinkingConfig(thinking_level=THINKING_LEVEL)

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**config),
    )
    return response.text


def _call_with_timeout(
    payload: str, image: Image.Image | None, model: str
) -> str:
    """Run _call_model but stop waiting after TIMEOUT_SECONDS.

    The abandoned request finishes in the background and its answer is ignored.
    """
    future = _executor.submit(_call_model, payload, image, model)
    try:
        return future.result(timeout=TIMEOUT_SECONDS)
    except FutureTimeout:
        raise TimeoutError(f"no answer from {model} after {TIMEOUT_SECONDS:.0f}s")


def _parse(raw: str) -> dict[int, str]:
    """Turn the model's JSON reply into {bubble id: translation}."""
    text = raw.strip()
    if text.startswith("```"):  # in case the model wraps JSON in a code fence
        text = text.strip("`").removeprefix("json").strip()

    data = json.loads(text)
    return {int(item["id"]): str(item["translation"]).strip() for item in data}


# Fake English of different lengths, used when MOCK_TRANSLATION=1 (see below)
MOCK_LINES = [
    "How did that happen?",
    "How can I fully understand this?",
    "Just stick to working with those Seoul guys.",
    "Three days after the incident, the whole school was talking about him.",
]


def translate_bubbles(
    bubbles: list[dict], image: Image.Image | None = None, series: dict | None = None
) -> dict[int, str]:
    """Translate bubbles (dicts with 'id' and 'text'). Returns {id: English}.

    Pass the page image so the model can see who is speaking to whom.
    """
    if not bubbles:
        return {}

    # Testing aid: set MOCK_TRANSLATION=1 in backend/.env to skip the API and use
    # fake English, so you can try the erase-and-letter step without Gemini.
    if os.getenv("MOCK_TRANSLATION", "0") == "1":
        print("[translate] MOCK mode: using fake English, no API call")
        return {b["id"]: MOCK_LINES[i % len(MOCK_LINES)] for i, b in enumerate(bubbles)}

    payload = build_prompt(bubbles, series)

    models = _model_list()
    last_error: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        model = models[attempt % len(models)]  # rotate through the list
        started = time.perf_counter()
        try:
            result = _parse(_call_with_timeout(payload, image, model))
            elapsed = time.perf_counter() - started
            print(f"[translate] {len(bubbles)} bubble(s) via {model} in {elapsed:.1f}s")
            return result
        except TranslationError:
            raise  # config problems (like a missing key) won't fix themselves
        except Exception as error:  # rate limits (429), overloads (503), bad JSON
            last_error = error
            elapsed = time.perf_counter() - started
            print(f"[translate] {model} failed after {elapsed:.1f}s: {str(error)[:150]}")
            time.sleep(2**attempt)  # wait 1s, then 2s, then give up

    raise TranslationError(
        f"Translation failed after {MAX_ATTEMPTS} tries: {last_error}"
    )