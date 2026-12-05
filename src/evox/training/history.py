"""Structured per-epoch training history."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EpochRecord:
    """Aggregated train/validation metrics for one completed epoch."""

    epoch: int
    train: dict[str, float]
    validation: dict[str, float] | None
    learning_rate: float
    duration_seconds: float


@dataclass
class TrainingHistory:
    """Append-only history returned by :class:`TrainingEngine`."""

    records: list[EpochRecord] = field(default_factory=list)

    def append(self, record: EpochRecord) -> None:
        if self.records and record.epoch <= self.records[-1].epoch:
            raise ValueError("Training history epochs must be strictly increasing.")
        self.records.append(record)

    def to_dict(self) -> dict[str, Any]:
        return {"records": [asdict(record) for record in self.records]}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrainingHistory:
        if not isinstance(raw, dict) or not isinstance(raw.get("records"), list):
            raise ValueError("Training history must contain a records list.")
        records = [EpochRecord(**record) for record in raw["records"]]
        history = cls()
        for record in records:
            history.append(record)
        return history
