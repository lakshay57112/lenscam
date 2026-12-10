import json

from app.lens.crew import build_crew, check_card, demo_response, run_lens
from app.lens.schemas import LensResult
from app.lens.tools import ImageSearchTool, InspectImageTool, SourceLog, WebSearchTool
from conftest import (MUG_CARD, fake_image_search, fake_text_search, mug_llm, mug_vision,
                      person_vision)


def run(vision=mug_vision, llm=None, hint="cup", text=fake_text_search, images=fake_image_search):
    return run_lens(b"jpeg", hint, llm=llm or mug_llm(), vision=vision, text_search=text, image_search=images)


def test_three_agents_run_in_order_and_each_uses_its_tools():
    llm = mug_llm()
    resp = run(llm=llm)
    assert [s.agent for s in resp.steps] == ["Vision Analyst", "Web Researcher", "Lens Reporter"]
    assert llm.seen == ["Vision Analyst", "Vision Analyst", "Web Researcher", "Web Researcher",
                        "Web Researcher", "Lens Reporter"]
    assert resp.result.name == "Ceramic coffee mug"


def test_only_links_and_images_a_search_returned_survive():
    resp = run()
    assert [l.url for l in resp.result.links] == ["https://en.wikipedia.org/wiki/Mug"]
    assert [i.image_url for i in resp.result.similar_images] == ["https://img.example/mug.jpg"]
    assert resp.dropped_links == 2


def test_a_person_in_the_photo_stops_the_searches():
    searched = []
    resp = run(vision=person_vision, hint=None,
               text=lambda q: searched.append(q) or fake_text_search(q),
               images=lambda q: searched.append(q) or fake_image_search(q))
    assert resp.privacy_blocked
    assert searched == []  # the search tools refused before calling the search engine
    assert "doesn't identify people" in resp.result.summary
    assert resp.result.links == [] and resp.result.similar_images == []


def test_person_label_skips_the_crew():
    calls = []
    resp = run(vision=lambda *a: calls.append(a) or mug_vision(*a), hint="person")
    assert resp.privacy_blocked and calls == []


def test_card_without_links_is_fine():
    card = {**MUG_CARD, "links": [], "similar_images": []}
    resp = run(llm=mug_llm(card))
    assert resp.dropped_links == 0 and resp.result.links == []


def test_check_card_normalises_trailing_slashes():
    log = SourceLog(web_urls={"https://example.com/page/"}, images={"https://img.example/a.jpg": "https://x.example"})
    card = LensResult.model_validate({**MUG_CARD, "links": [{"title": "p", "url": "https://example.com/page"}],
                                      "similar_images": [{"title": "a", "image_url": "https://img.example/a.jpg",
                                                          "page_url": "https://x.example"}]})
    checked, dropped = check_card(card, log)
    assert dropped == 0 and len(checked.links) == 1 and len(checked.similar_images) == 1


def test_web_search_tool_keeps_only_web_links():
    log = SourceLog()
    out = json.loads(WebSearchTool(fake_text_search, log)._run("mug"))
    assert [r["url"] for r in out] == ["https://en.wikipedia.org/wiki/Mug"]
    assert log.web_urls == {"https://en.wikipedia.org/wiki/Mug"}


def test_image_search_tool_keeps_only_https_images():
    log = SourceLog()
    out = json.loads(ImageSearchTool(fake_image_search, log)._run("mug"))
    assert [r["image_url"] for r in out] == ["https://img.example/mug.jpg"]


def test_inspect_tool_records_what_vision_saw():
    log = SourceLog()
    out = json.loads(InspectImageTool(person_vision, b"x", None, log)._run())
    assert out["is_person"] and log.saw_person


def test_crew_has_three_tasks_with_context():
    log = SourceLog()
    crew = build_crew(mug_llm(), InspectImageTool(mug_vision, b"x", "cup", log),
                      WebSearchTool(fake_text_search, log), ImageSearchTool(fake_image_search, log), "cup")
    assert [a.role for a in crew.agents] == ["Vision Analyst", "Web Researcher", "Lens Reporter"]
    contexts = [t.context if isinstance(t.context, list) else [] for t in crew.tasks]
    assert [len(c) for c in contexts] == [0, 1, 2]
    assert crew.tasks[-1].output_pydantic is LensResult
    assert [t.name for t in crew.agents[1].tools] == ["web_search", "image_search"]
    assert crew.agents[2].tools == []


def test_demo_response_is_marked_and_honest():
    resp = demo_response("cell phone", 0.87)
    assert resp.demo and resp.result.confidence == "low"
    assert "87%" in resp.result.facts[0]
    assert resp.result.links[0].url == "https://en.wikipedia.org/wiki/Special:Search?search=cell+phone"
