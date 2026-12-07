from typing import Literal

from pydantic import BaseModel, Field


class Claim(BaseModel):
    text: str = Field(description="One atomic statement about the image")
    source: Literal["image", "retrieved", "both"] = Field(
        description="Where the support comes from: seen in the query image, or only in similar cases' captions")
    evidence: str = Field(description="What is visible, or which retrieved case rank supports it")


class Caption(BaseModel):
    modality: str
    anatomy: str
    claims: list[Claim]
    caption: str = Field(description="Final 1-2 sentence caption, using only the claims above")
    needs_human_review: bool
    review_reason: str | None = None


class ClaimVerdict(BaseModel):
    claim: str
    verdict: Literal["supported", "unsupported", "uncertain"]
    note: str


class CriticResult(BaseModel):
    verdicts: list[ClaimVerdict]
