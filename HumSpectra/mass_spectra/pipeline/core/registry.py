"""Реестр алгоритмов: карточки, версии, JSON Schema параметров."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Type

from pydantic import BaseModel

from .hashing import hash_json

_VERSION_RE = re.compile(r"^\d+(\.\d+){0,2}$")


class RegistryError(Exception):
    pass


class DuplicateAlgorithm(RegistryError):
    pass


class UnknownAlgorithm(RegistryError):
    pass


class InvalidCard(RegistryError):
    pass


def _norm_version(v: str) -> str:
    if not isinstance(v, str) or not _VERSION_RE.match(v):
        raise InvalidCard(f"version must be semver-like, got {v!r}")
    parts = [int(x) for x in v.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return ".".join(str(x) for x in parts)


@dataclass(frozen=True)
class AlgorithmCard:
    """Метаданные алгоритма одного шага."""
    stage: str
    id: str
    version: str
    params_model: Type[BaseModel]
    runner: Optional[Callable] = None
    deterministic: bool = True
    citation: Optional[str] = None
    description: str = ""

    def __post_init__(self):
        if not self.stage or not self.id:
            raise InvalidCard("stage and id must be non-empty")
        if not isinstance(self.params_model, type) or not issubclass(self.params_model, BaseModel):
            raise InvalidCard("params_model must be a pydantic BaseModel subclass")
        object.__setattr__(self, "version", _norm_version(self.version))
        if self.runner is not None and not callable(self.runner):
            raise InvalidCard("runner must be callable or None")

    @property
    def key(self) -> Tuple[str, str, str]:
        return self.stage, self.id, self.version

    def params_schema(self) -> Dict[str, Any]:
        return self.params_model.model_json_schema()

    def validate_params(self, data: Any) -> BaseModel:
        return self.params_model.model_validate(data)

    def hash_params(self, params: Any) -> str:
        if isinstance(params, BaseModel):
            data = params.model_dump(mode="json")
        elif isinstance(params, dict):
            data = params
        else:
            raise TypeError("params must be BaseModel or dict")
        return hash_json(data)

    def describe(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "id": self.id,
            "version": self.version,
            "deterministic": self.deterministic,
            "citation": self.citation,
            "description": self.description,
            "params_schema": self.params_schema(),
        }


@dataclass
class Registry:
    _cards: Dict[Tuple[str, str, str], AlgorithmCard] = field(default_factory=dict)

    def add(self, card: AlgorithmCard) -> AlgorithmCard:
        if card.key in self._cards:
            raise DuplicateAlgorithm(f"duplicate algorithm {card.key}")
        self._cards[card.key] = card
        return card

    def clear(self) -> None:
        self._cards.clear()

    def remove(self, key: Tuple[str, str, str]) -> None:
        self._cards.pop(key, None)

    def get(self, stage: str, id: str, version: Optional[str] = None) -> AlgorithmCard:
        if version is not None:
            key = (stage, id, _norm_version(version))
            if key not in self._cards:
                raise UnknownAlgorithm(f"unknown algorithm {key}")
            return self._cards[key]
        candidates = [c for c in self._cards.values() if c.stage == stage and c.id == id]
        if not candidates:
            raise UnknownAlgorithm(f"unknown algorithm {stage}.{id}")
        return max(candidates, key=lambda c: tuple(int(x) for x in c.version.split(".")))

    def list(self, stage: Optional[str] = None) -> List[AlgorithmCard]:
        cards = [c for c in self._cards.values() if stage is None or c.stage == stage]
        return sorted(cards, key=lambda c: (c.stage, c.id, c.version))

    def describe(self, stage: Optional[str] = None) -> List[Dict[str, Any]]:
        return [c.describe() for c in self.list(stage)]

    def __contains__(self, key: Tuple[str, str, str]) -> bool:
        return key in self._cards

    def __len__(self) -> int:
        return len(self._cards)


registry = Registry()


def register_card(card: AlgorithmCard, reg: Optional[Registry] = None) -> AlgorithmCard:
    """Добавить карточку в реестр (по умолчанию в глобальный)."""
    return (registry if reg is None else reg).add(card)


def algorithm(stage: str, id: str, version: str, params_model: Type[BaseModel],
              deterministic: bool = True, citation: Optional[str] = None,
              description: str = "", reg: Optional[Registry] = None):
    """Декоратор: регистрирует класс алгоритма (класс становится runner)."""
    def deco(cls):
        card = AlgorithmCard(stage=stage, id=id, version=version, params_model=params_model,
                             runner=cls, deterministic=deterministic, citation=citation,
                             description=description)
        (registry if reg is None else reg).add(card)
        return cls
    return deco
