import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.lens.crew import demo_response
from app.main import create_app
from conftest import make_image


def client(runner=None, **overrides) -> TestClient:
    settings = Settings(gemini_api_key=overrides.pop("key", ""), **overrides)
    return TestClient(create_app(settings, runner))


def post(c, data=None, label="cup", score="0.9", name="crop.jpg", mime="image/jpeg"):
    form = {k: v for k, v in {"label": label, "score": score}.items() if v is not None}
    return c.post("/api/lens", files={"image": (name, data if data is not None else make_image(), mime)}, data=form)


def test_health_reports_demo_mode():
    assert client().get("/api/health").json() == {"status": "ok", "demo_mode": True, "model": None}


def test_health_shows_model_when_a_key_is_set():
    c = client(runner=lambda *a: demo_response(None, None), key="k", gemini_model="gemini-x")
    assert c.get("/api/health").json()["model"] == "gemini-x"


def test_demo_lens_returns_a_card():
    r = post(client())
    assert r.status_code == 200
    body = r.json()
    assert body["demo"] is True and body["result"]["name"] == "Cup"


def test_runner_receives_clean_jpeg_and_label():
    seen = {}

    def runner(image, label, score):
        seen.update(image=image, label=label, score=score)
        return demo_response(label, score)

    post(client(runner=runner), label="Cell Phone!", score="0.75")
    assert seen["image"][:2] == b"\xff\xd8" and seen["label"] == "cell phone" and seen["score"] == 0.75


def test_out_of_range_score_is_ignored():
    seen = {}
    post(client(runner=lambda i, l, s: seen.update(s=s) or demo_response(l, s)), score="7")
    assert seen["s"] is None


def test_person_label_is_blocked_before_the_runner():
    calls = []
    r = post(client(runner=lambda *a: calls.append(a)), label="person")
    assert r.json()["privacy_blocked"] is True and calls == []


@pytest.mark.parametrize("data,status", [(b"hello", 415), (b"", 400)])
def test_bad_uploads(data, status):
    r = post(client(), data=data)
    assert r.status_code == status and "error" in r.json()


def test_oversized_upload_is_413():
    r = post(client(max_upload_bytes=1000), data=make_image(size=(800, 800)))
    assert r.status_code == 413


def test_missing_image_is_422():
    assert client().post("/api/lens", data={"label": "cup"}).status_code == 422


def test_rate_limit_is_per_client():
    c = client(rate_limit_per_minute=2)
    assert [post(c).status_code for _ in range(3)] == [200, 200, 429]
    other = c.post("/api/lens", files={"image": ("c.jpg", make_image(), "image/jpeg")},
                   headers={"x-forwarded-for": "10.0.0.9"})
    assert other.status_code == 200


def test_runner_errors_are_502_without_details():
    def broken(*a):
        raise RuntimeError("API key AIza-secret rejected")

    r = post(client(runner=broken))
    assert r.status_code == 502 and "secret" not in r.text


def test_slow_runs_time_out_with_504():
    r = post(client(runner=lambda *a: time.sleep(2) or demo_response(None, None), timeout_s=1))
    assert r.status_code == 504


def test_web_page_is_served():
    r = client().get("/")
    assert r.status_code == 200 and "LensCam" in r.text


def test_unknown_path_is_json_404():
    r = client().get("/nope.txt")
    assert r.status_code == 404 and r.json() == {"error": "Not Found"}
