"""两层选项预取缓存模型。"""

from __future__ import annotations

from pydantic import Field, field_validator, model_validator

from .base import MADNEModel
from .framework import Branch, RiskLevel


class CachedChoice(MADNEModel):
    """预生成的选项节点。

    path 的第一段是当前分支 ID：
    - 下一层选项：["B", "B1"]
    - 第二层选项：["B", "B1", "B1a"]
    """

    path: list[str] = Field(min_length=2, max_length=3)
    description: str = Field(min_length=1)
    risk_level: RiskLevel = "medium"
    requirements: list[str] = Field(default_factory=list)

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("CachedChoice.path 不能包含空 ID")
        if len(value) != len(set(value)):
            raise ValueError("CachedChoice.path 的 ID 不能重复")
        return value

    @property
    def choice_id(self) -> str:
        return ".".join(self.path)

    @property
    def depth(self) -> int:
        """1 = 下一层选项，2 = 第二层选项。"""
        return len(self.path) - 1


class ChoiceCache(MADNEModel):
    """某次输出对应的两层选项缓存。"""

    session_id: str = ""
    cycle: int = 0
    framework_hash: str = ""
    options: list[CachedChoice] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_tree(self) -> "ChoiceCache":
        ids = [option.choice_id for option in self.options]
        if len(ids) != len(set(ids)):
            raise ValueError("ChoiceCache 存在重复的选项路径")

        depth_one = {
            option.choice_id
            for option in self.options
            if option.depth == 1
        }
        for option in self.options:
            if option.depth == 2:
                parent = ".".join(option.path[:-1])
                if parent not in depth_one:
                    raise ValueError(f"第二层选项缺少父节点: {option.choice_id}")
        return self

    def next_choices(self, branch_id: str) -> list[CachedChoice]:
        return [
            option
            for option in self.options
            if option.depth == 1 and option.path[0] == branch_id
        ]

    def grandchildren(
        self,
        branch_id: str,
        next_choice_id: str,
    ) -> list[CachedChoice]:
        prefix = (
            next_choice_id
            if next_choice_id.startswith(f"{branch_id}.")
            else f"{branch_id}.{next_choice_id}"
        )
        return [
            option
            for option in self.options
            if option.depth == 2 and option.choice_id.startswith(prefix + ".")
        ]

    def as_branches(self, branch_id: str) -> list[Branch]:
        return [
            Branch(
                branch_id=option.path[-1],
                description=option.description,
                risk_level=option.risk_level,
                requirements=option.requirements,
            )
            for option in self.next_choices(branch_id)
        ]
