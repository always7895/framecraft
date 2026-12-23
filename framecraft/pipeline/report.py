"""report.json of an autopilot run. Status and error codes are part of the format: programs may rely on them, texts may change."""
from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict

from framecraft.backends.base import Versioned


class Status(StrEnum):
    PASS = "PASS"
    HOLD = "HOLD"        # package ready, nothing sent
    WAITING = "WAITING"  # run the same command again later or after adding a file
    FAIL = "FAIL"


class ErrorCode(StrEnum):
    NONE = ""
    TIMING_INVALID = "TIMING_INVALID"
    ENGINE_UNAVAILABLE = "ENGINE_UNAVAILABLE"
    STOCK_UNAVAILABLE = "STOCK_UNAVAILABLE"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"  # a source plugin
    STORYBOARD_INVALID = "STORYBOARD_INVALID"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    SCHEDULE_INVALID = "SCHEDULE_INVALID"
    CLIP_MISSING = "CLIP_MISSING"
    CLIP_INVALID = "CLIP_INVALID"
    LOOK_INVALID = "LOOK_INVALID"
    AUDIO_LENGTH = "AUDIO_LENGTH"
    AUDIO_INVALID = "AUDIO_INVALID"
    QUALITY_GATE = "QUALITY_GATE"
    RULES = "RULES"
    APPROVAL_STALE = "APPROVAL_STALE"  # --approve-publish without a film on HOLD that somebody could have watched; no file is written for it
    RIGHTS_BLOCKED = "RIGHTS_BLOCKED"
    PUBLISH_BLOCKED = "PUBLISH_BLOCKED"
    PUBLISH_FAILED = "PUBLISH_FAILED"
    PUBLISH_UNKNOWN = "PUBLISH_UNKNOWN"
    PUBLISH_PROCESSING = "PUBLISH_PROCESSING"
    # printed by autopilot --topic, before there is a brief and so a report
    LLM_NOT_CONFIGURED = "LLM_NOT_CONFIGURED"
    LLM_REQUEST_FAILED = "LLM_REQUEST_FAILED"
    LLM_BAD_JSON = "LLM_BAD_JSON"
    LLM_BAD_PLAN = "LLM_BAD_PLAN"


class Stage(BaseModel):
    """Every stage has these fields; the rest depends on the stage."""
    model_config = ConfigDict(extra="allow", frozen=True)
    stage: int  # 0: preparation, then 1 to 8 as in the README
    name: str
    status: Status
    error_code: ErrorCode = ErrorCode.NONE
    detail: str = ""
    took_s: float = 0


class Report(Versioned):
    brief: str
    brief_sha256: str = ""  # of brief.json as it was when the run began; another one now means that nobody has watched the film of it
    status: Status
    error_code: ErrorCode = ErrorCode.NONE
    variants: str
    took_s: float
    stages: tuple[Stage, ...]
    forecast: dict[str, Any]
