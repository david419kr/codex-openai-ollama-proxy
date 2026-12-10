from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Usage(BaseModel):
    """Normalized totals plus all upstream usage details, including future fields."""

    model_config = ConfigDict(extra="allow")

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
