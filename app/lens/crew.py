"""The Lens crew: three CrewAI agents that turn a clicked crop into a Lens card.

    Vision Analyst  -> looks at the crop with Gemini (inspect_image)
    Web Researcher  -> searches the web and finds similar images (web_search, image_search)
    Lens Reporter   -> writes the card from the other two agents' notes only

After the crew finishes, plain code checks the card: every link and image must be
one a search tool really returned, and nothing is said about a person.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable
from urllib.parse import quote_plus

from crewai import Agent, Crew, Process, Task

from .schemas import Link, LensResponse, LensResult, SimilarImage, Step
from .tools import (
    ImageSearchTool,
    InspectImageTool,
    SourceLog,
    WebSearchTool,
    ddgs_images,
    ddgs_text,
    known_url,
)

PRIVACY_MESSAGE = (
    "LensCam doesn't identify people. Click an object instead, like a bottle, a phone or a book."
)


def build_crew(llm: Any, inspect: InspectImageTool, web: WebSearchTool, images: ImageSearchTool,
               hint: str | None) -> Crew:
    vision = Agent(
        role="Vision Analyst",
        goal="Work out exactly what object is in the clicked photo, and say how sure you are",
        backstory=(
            "You describe what is really visible, read labels carefully, and say 'not sure' rather "
            "than guess. You never try to identify people."
        ),
        tools=[inspect],
        llm=llm,
        max_iter=3,
        allow_delegation=False,
        verbose=False,
    )
    researcher = Agent(
        role="Web Researcher",
        goal="Find reliable facts, useful pages and visually similar images for the identified object",
        backstory=(
            "You run focused searches, prefer manufacturer pages, encyclopedias and well-known shops, "
            "and keep every URL exactly as the tools return it. You never search for people."
        ),
        tools=[web, images],
        llm=llm,
        max_iter=5,
        allow_delegation=False,
        verbose=False,
    )
    reporter = Agent(
        role="Lens Reporter",
        goal="Write a short, accurate Lens card using only what the other agents found",
        backstory="You write plainly for a general audience and never add facts or links nobody found.",
        tools=[],
        llm=llm,
        max_iter=2,
        allow_delegation=False,
        verbose=False,
    )

    hint_text = f"The on-device detector guessed '{hint}'." if hint else "There is no detector guess."
    identify = Task(
        description=(
            "Call inspect_image once to look at the photo the user clicked. "
            f"{hint_text} It can be wrong, so trust the photo. "
            "Report the object's most specific name (brand or model only if readable), its category, "
            "any visible text and your confidence. If the photo shows a person, say only that, and "
            "describe the objects in it."
        ),
        expected_output="A short identification note: name, category, visible text, confidence.",
        agent=vision,
    )
    research = Task(
        description=(
            "Using the identification, call web_search with the object's most specific name to find "
            "facts and useful pages, then call image_search to find visually similar items. Search at "
            "most twice with each tool. Never search for a person."
        ),
        expected_output=(
            "Facts, each with the URL it came from, then the similar images as JSON exactly as "
            "image_search returned them (title, image_url, page_url)."
        ),
        agent=researcher,
        context=[identify],
    )
    report = Task(
        description=(
            "Write the Lens card. Use only the identification and research notes. Give three to five "
            "short facts. Copy every link and image URL exactly from the research notes; never invent "
            "or shorten one. Set confidence to the Vision Analyst's confidence."
        ),
        expected_output="The Lens card as structured data.",
        agent=reporter,
        context=[identify, research],
        output_pydantic=LensResult,
    )
    return Crew(agents=[vision, researcher, reporter], tasks=[identify, research, report],
                process=Process.sequential, verbose=False)


def privacy_response(steps: list[Step] | None = None) -> LensResponse:
    return LensResponse(
        result=LensResult(name="Person", category="person", summary=PRIVACY_MESSAGE, confidence="high"),
        steps=steps or [],
        privacy_blocked=True,
    )


def demo_response(hint: str | None, score: float | None) -> LensResponse:
    """What the Lens shows when the server has no Gemini key."""
    name = hint or "Unknown object"
    facts = []
    if hint and score is not None:
        facts.append(f"Your browser's COCO-SSD model detected a {hint} with {round(score * 100)}% confidence.")
    facts.append("Demo mode: add a GEMINI_API_KEY to the server for a real search by the three Lens agents.")
    links = []
    if hint:
        links.append(Link(title=f"Search Wikipedia for '{hint}'",
                          url=f"https://en.wikipedia.org/wiki/Special:Search?search={quote_plus(hint)}"))
    return LensResponse(
        result=LensResult(name=name.title(), category="detected object",
                          summary="This answer comes from the on-device detector only.",
                          confidence="low", facts=facts, links=links),
        demo=True,
    )


def check_card(card: LensResult, log: SourceLog) -> tuple[LensResult, int]:
    """Keep only links and images a search tool really returned."""
    links = [l for l in card.links if known_url(l.url, log.web_urls)]
    images = [i for i in card.similar_images if known_url(i.image_url, log.images)]
    dropped = (len(card.links) - len(links)) + (len(card.similar_images) - len(images))
    return card.model_copy(update={"links": links[:6], "similar_images": images[:6]}), dropped


def _parse_card(output: Any) -> LensResult:
    if getattr(output, "pydantic", None) is not None:
        return LensResult.model_validate(output.pydantic.model_dump())
    raw = str(getattr(output, "raw", output))
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("The Reporter did not return a Lens card.")
    return LensResult.model_validate(json.loads(match.group(0)))


def _steps(output: Any) -> list[Step]:
    steps = []
    for t in getattr(output, "tasks_output", []) or []:
        text = " ".join(str(getattr(t, "raw", "")).split())
        steps.append(Step(agent=str(getattr(t, "agent", "") or "Agent"), summary=text[:280]))
    return steps


def run_lens(image: bytes, hint: str | None, *, llm: Any, vision: Callable[..., dict],
             text_search: Callable[[str], list[dict]] = ddgs_text,
             image_search: Callable[[str], list[dict]] = ddgs_images) -> LensResponse:
    """Run the crew on one crop. `llm` and `vision` come from the caller so tests can fake them."""
    if hint == "person":
        return privacy_response()
    log = SourceLog()
    crew = build_crew(
        llm,
        InspectImageTool(vision, image, hint, log),
        WebSearchTool(text_search, log),
        ImageSearchTool(image_search, log),
        hint,
    )
    output = crew.kickoff()
    steps = _steps(output)
    if log.saw_person:
        return privacy_response(steps[:1])
    card, dropped = check_card(_parse_card(output), log)
    return LensResponse(result=card, steps=steps, dropped_links=dropped)
