"""FastAPI app: serves the web page and the Lens API.

Run locally:  uvicorn app.main:app --reload
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import Settings
from .lens.crew import demo_response, privacy_response, run_lens
from .lens.images import ImageError, clean_label, prepare_image
from .lens.schemas import LensResponse

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
log = logging.getLogger("lenscam")

# A runner takes (jpeg bytes, label, score) and returns a LensResponse.
Runner = Callable[[bytes, "str | None", "float | None"], LensResponse]


class RateLimiter:
    """At most `limit` Lens searches per client per minute, kept in memory."""

    def __init__(self, limit: int, window_s: float = 60.0):
        self.limit, self.window = limit, window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        hits = self._hits[key]
        while hits and now - hits[0] > self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True


def default_runner(settings: Settings) -> Runner:
    if settings.demo_mode:
        return lambda image, label, score: demo_response(label, score)

    from crewai import LLM

    from .lens.tools import GeminiVision

    llm = LLM(model=f"gemini/{settings.gemini_model}", api_key=settings.gemini_api_key, temperature=0.2)
    vision = GeminiVision(settings.gemini_api_key, settings.gemini_model)
    return lambda image, label, score: run_lens(image, label, llm=llm, vision=vision)


def client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def create_app(settings: Settings | None = None, runner: Runner | None = None) -> FastAPI:
    settings = settings or Settings()
    runner = runner or default_runner(settings)
    limiter = RateLimiter(settings.rate_limit_per_minute)
    busy = asyncio.Semaphore(settings.max_concurrent)

    app = FastAPI(title="LensCam", docs_url="/api/docs", openapi_url="/api/openapi.json")

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "demo_mode": settings.demo_mode,
                "model": None if settings.demo_mode else settings.gemini_model}

    @app.post("/api/lens", response_model=LensResponse)
    async def lens(request: Request, image: UploadFile = File(...), label: str | None = Form(None),
                   score: float | None = Form(None)) -> LensResponse:
        if not limiter.allow(client_key(request)):
            raise HTTPException(429, "Too many searches. Wait a minute and try again.")
        data = await image.read(settings.max_upload_bytes + 1)
        try:
            jpeg = prepare_image(data, settings.max_upload_bytes)
        except ImageError as e:
            raise HTTPException(e.status, e.message)
        hint = clean_label(label)
        if score is not None and not 0.0 <= score <= 1.0:
            score = None
        if hint == "person":
            return privacy_response()
        try:
            async with busy:
                return await asyncio.wait_for(asyncio.to_thread(runner, jpeg, hint, score), settings.timeout_s)
        except asyncio.TimeoutError:
            raise HTTPException(504, "The Lens agents took too long. Try again.")
        except HTTPException:
            raise
        except Exception:  # model or search outage: keep details in the server log only
            log.exception("Lens run failed")
            raise HTTPException(502, "The Lens agents could not finish. Try again in a moment.")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
