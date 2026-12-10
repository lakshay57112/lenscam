import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import app  # noqa: E402,F401  (turns CrewAI telemetry off before crewai is imported)
from fake_llm import ScriptedLLM  # noqa: E402


def make_image(fmt: str = "JPEG", size=(64, 48), exif: bool = False) -> bytes:
    img = Image.new("RGB", size, (200, 120, 40))
    out = io.BytesIO()
    kwargs = {}
    if exif:
        ex = Image.Exif()
        ex[0x010F] = "SecretCam"  # camera make
        kwargs["exif"] = ex.tobytes()
    img.save(out, format=fmt, **kwargs)
    return out.getvalue()


@pytest.fixture
def jpeg() -> bytes:
    return make_image()


MUG_CARD = {
    "name": "Ceramic coffee mug",
    "category": "kitchenware",
    "summary": "A white ceramic mug for hot drinks.",
    "confidence": "high",
    "facts": ["Mugs are usually made of ceramic."],
    "links": [
        {"title": "Mug - Wikipedia", "url": "https://en.wikipedia.org/wiki/Mug"},
        {"title": "Invented page", "url": "https://not-searched.example/mug"},
    ],
    "similar_images": [
        {"title": "White mug", "image_url": "https://img.example/mug.jpg", "page_url": "https://shop.example/mug"},
        {"title": "Invented image", "image_url": "https://img.example/invented.jpg", "page_url": "https://shop.example/x"},
    ],
}


def mug_llm(card: dict | None = None) -> ScriptedLLM:
    return ScriptedLLM(
        model="scripted",
        steps={
            "Vision Analyst": [("inspect_image", {"focus": ""})],
            "Web Researcher": [("web_search", {"query": "ceramic coffee mug"}),
                               ("image_search", {"query": "white ceramic mug"})],
        },
        answers={
            "Vision Analyst": "A white ceramic coffee mug. Confidence: high.",
            "Web Researcher": "Mugs are ceramic (https://en.wikipedia.org/wiki/Mug).",
            "Lens Reporter": json.dumps(card or MUG_CARD),
        },
    )


def mug_vision(image, hint, focus):
    return {"name": "coffee mug", "category": "kitchenware", "brand": "", "visible_text": "",
            "description": "A white mug.", "is_person": False, "confidence": "high"}


def person_vision(image, hint, focus):
    return {"name": "person", "category": "person", "brand": "", "visible_text": "",
            "description": "Someone wearing a blue shirt.", "is_person": True, "confidence": "high"}


def fake_text_search(query):
    return [{"title": "Mug - Wikipedia", "href": "https://en.wikipedia.org/wiki/Mug", "body": "A mug is a cup."},
            {"title": "Not a web link", "href": "javascript:alert(1)", "body": ""}]


def fake_image_search(query):
    return [{"title": "White mug", "image": "https://img.example/mug.jpg", "url": "https://shop.example/mug"},
            {"title": "Plain http image", "image": "http://img.example/insecure.jpg", "url": "https://shop.example/y"}]
