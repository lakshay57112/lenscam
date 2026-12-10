"""Data shapes shared by the crew, the API and the tests."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Link(BaseModel):
    title: str = Field(description="Page title, as the search tool returned it")
    url: str = Field(description="Page URL, copied exactly from the search results")


class SimilarImage(BaseModel):
    title: str = Field(description="Image title, as the image search tool returned it")
    image_url: str = Field(description="Image URL, copied exactly from the image search results")
    page_url: str = Field(description="Page the image comes from, copied exactly from the image search results")


class LensResult(BaseModel):
    """The Lens card the Reporter writes."""

    name: str = Field(description="Most specific name of the object, e.g. 'Logitech MX Master 3S mouse'")
    category: str = Field(description="Broad category, e.g. 'computer accessory'")
    summary: str = Field(description="Two or three plain sentences about what it is")
    confidence: Literal["high", "medium", "low"] = Field(description="How sure the identification is")
    facts: list[str] = Field(default_factory=list, description="Three to five short facts backed by the research")
    links: list[Link] = Field(default_factory=list, description="Useful pages found by web search")
    similar_images: list[SimilarImage] = Field(default_factory=list, description="Visually similar images found by image search")


class VisionReport(BaseModel):
    """What Gemini sees in the clicked crop."""

    name: str = Field(description="Most specific name of the main object; include brand or model only if readable")
    category: str = Field(description="Broad category of the object")
    brand: str = Field(default="", description="Brand, only if visible in the photo; otherwise empty")
    visible_text: str = Field(default="", description="Any text readable in the photo; otherwise empty")
    description: str = Field(description="One or two sentences describing the object (colour, material, shape)")
    is_person: bool = Field(description="True if the main subject is a person or a face")
    confidence: Literal["high", "medium", "low"]


class Step(BaseModel):
    agent: str
    summary: str


class LensResponse(BaseModel):
    result: LensResult
    steps: list[Step] = Field(default_factory=list)
    demo: bool = False
    privacy_blocked: bool = False
    dropped_links: int = Field(default=0, description="Links or images the Reporter wrote that no search returned")
