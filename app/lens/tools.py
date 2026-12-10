"""Tools the Lens agents can call, and the log that records what they returned.

Every URL the final card may show has to come from one of these tools. The log
keeps that list, so the API can drop any link the Reporter made up.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from .schemas import VisionReport

VISION_PROMPT = """You are the eyes of a visual search app. The photo is a crop from a webcam frame
that the user clicked. Identify the main object.

Rules:
- Name the object as specifically as the photo allows. Give a brand or model only if you can read
  it or it is unmistakable; otherwise use a generic name.
- Copy any readable text exactly.
- Never identify a real person or guess who they are, even if they look famous. If the main subject
  is a person or a face, set is_person to true and describe only the objects or clothing, generically.
- If the photo is unclear, say so and set confidence to low.
{extra}"""


@dataclass
class SourceLog:
    """What the tools actually returned during one Lens run."""

    vision: list[dict[str, Any]] = field(default_factory=list)
    web_urls: set[str] = field(default_factory=set)
    images: dict[str, str] = field(default_factory=dict)  # image_url -> page_url
    calls: list[str] = field(default_factory=list)

    @property
    def saw_person(self) -> bool:
        return any(v.get("is_person") for v in self.vision)


def _norm(url: str) -> str:
    return url.strip().rstrip("/")


def known_url(url: str, known: set[str] | dict[str, str]) -> bool:
    return _norm(url) in {_norm(u) for u in known}


# ---- the Gemini vision call -------------------------------------------------

class GeminiVision:
    """Ask Gemini what is in the crop. Returns a VisionReport as a dict."""

    def __init__(self, api_key: str, model: str):
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    def __call__(self, image: bytes, hint: str | None, focus: str) -> dict[str, Any]:
        from google.genai import types

        extra = []
        if hint:
            extra.append(f"An on-device object detector guessed: '{hint}'. It can be wrong.")
        if focus:
            extra.append(f"Look closely at: {focus}")
        prompt = VISION_PROMPT.format(extra="\n".join(extra))
        resp = self._client.models.generate_content(
            model=self._model,
            contents=[types.Part.from_bytes(data=image, mime_type="image/jpeg"), prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=VisionReport,
                temperature=0.2,
            ),
        )
        return VisionReport.model_validate_json(resp.text).model_dump()


# ---- web search (DuckDuckGo through the ddgs package, no key needed) -------

def ddgs_text(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    from ddgs import DDGS

    return DDGS().text(query, max_results=max_results, safesearch="moderate")


def ddgs_images(query: str, max_results: int = 6) -> list[dict[str, Any]]:
    from ddgs import DDGS

    return DDGS().images(query, max_results=max_results, safesearch="moderate")


# ---- CrewAI tools ------------------------------------------------------------

PERSON_BLOCK = "Blocked: the photo shows a person, and LensCam does not search for people."

class InspectImageInput(BaseModel):
    focus: str = Field(default="", description="Optional: a detail to look at closely, such as 'the label text'")


class InspectImageTool(BaseTool):
    name: str = "inspect_image"
    description: str = (
        "Look at the photo the user clicked. Returns JSON with name, category, brand, "
        "visible_text, description, is_person and confidence."
    )
    args_schema: type[BaseModel] = InspectImageInput
    _vision: Callable[[bytes, str | None, str], dict[str, Any]] = PrivateAttr()
    _image: bytes = PrivateAttr()
    _hint: str | None = PrivateAttr()
    _log: SourceLog = PrivateAttr()

    def __init__(self, vision, image: bytes, hint: str | None, log: SourceLog, **kwargs):
        super().__init__(**kwargs)
        self._vision, self._image, self._hint, self._log = vision, image, hint, log

    def _run(self, focus: str = "") -> str:
        self._log.calls.append("inspect_image")
        report = self._vision(self._image, self._hint, focus or "")
        self._log.vision.append(report)
        return json.dumps(report)


class QueryInput(BaseModel):
    query: str = Field(description="What to search for, e.g. 'Logitech MX Master 3S mouse'")


class WebSearchTool(BaseTool):
    name: str = "web_search"
    description: str = "Search the web. Returns up to 5 results as JSON: title, url, snippet."
    args_schema: type[BaseModel] = QueryInput
    _search: Callable[[str], list[dict[str, Any]]] = PrivateAttr()
    _log: SourceLog = PrivateAttr()

    def __init__(self, search, log: SourceLog, **kwargs):
        super().__init__(**kwargs)
        self._search, self._log = search, log

    def _run(self, query: str) -> str:
        self._log.calls.append(f"web_search: {query}")
        if self._log.saw_person:
            return PERSON_BLOCK
        rows = []
        for r in self._search(query)[:5]:
            url = str(r.get("href") or r.get("url") or "")
            if not url.startswith(("http://", "https://")):
                continue
            self._log.web_urls.add(url)
            rows.append({"title": str(r.get("title", ""))[:200], "url": url, "snippet": str(r.get("body", ""))[:400]})
        return json.dumps(rows) if rows else "No results."


class ImageSearchTool(BaseTool):
    name: str = "image_search"
    description: str = (
        "Search the web for images. Returns up to 6 results as JSON: title, image_url, page_url. "
        "Use it to find visually similar items."
    )
    args_schema: type[BaseModel] = QueryInput
    _search: Callable[[str], list[dict[str, Any]]] = PrivateAttr()
    _log: SourceLog = PrivateAttr()

    def __init__(self, search, log: SourceLog, **kwargs):
        super().__init__(**kwargs)
        self._search, self._log = search, log

    def _run(self, query: str) -> str:
        self._log.calls.append(f"image_search: {query}")
        if self._log.saw_person:
            return PERSON_BLOCK
        rows = []
        for r in self._search(query)[:6]:
            image_url = str(r.get("image") or r.get("thumbnail") or "")
            page_url = str(r.get("url") or "")
            if not (image_url.startswith("https://") and page_url.startswith(("http://", "https://"))):
                continue
            self._log.images[image_url] = page_url
            rows.append({"title": str(r.get("title", ""))[:200], "image_url": image_url, "page_url": page_url})
        return json.dumps(rows) if rows else "No results."
