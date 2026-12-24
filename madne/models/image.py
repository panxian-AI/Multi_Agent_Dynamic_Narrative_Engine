"""插图数据契约：交付给游戏引擎 / 桌面 UI 的生图结果。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import Field

from .base import MADNEModel

ConsistencyMode = Literal["self_attn", "id_injection"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ImageCharacter(MADNEModel):
    """参与本张插图的角色及其稳定外观描述。"""

    npc_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    appearance: str = ""


class ImageMetrics(MADNEModel):
    """人物一致性验收指标（本地计算，缺失依赖时为空）。"""

    clip_i: float | None = Field(default=None, ge=0.0, le=1.0)
    dino: float | None = Field(default=None, ge=0.0, le=1.0)
    reference_count: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)


class Illustration(MADNEModel):
    """单回合场景插图。

    ``relative_path`` 相对 ``Settings.data_dir``，桌面端可直接读取；
    ``url`` 是 REST 静态资源路径（``/assets/{session}/{filename}``）。
    """

    scene_id: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    prompt: str
    negative_prompt: str = ""
    seed: int = 0
    width: int = Field(default=1024, ge=1)
    height: int = Field(default=768, ge=1)
    consistency_mode: ConsistencyMode = "self_attn"
    relative_path: str = Field(min_length=1)
    url: str = Field(min_length=1)
    characters: list[ImageCharacter] = Field(default_factory=list)
    reference_images: list[str] = Field(default_factory=list)
    metrics: ImageMetrics | None = None
    warnings: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now)
