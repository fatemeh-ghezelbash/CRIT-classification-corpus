"""Internal data types. Original sensitive text stays in memory unless opt-in private report."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TextMap:
    row_index: int
    window_start: int
    window_end: int
    field_start: int
    field_end: int


@dataclass
class Unit:
    text: str
    spans: list[tuple[int, int, int, int, int]] = field(default_factory=list)
    # (row_index, unit_char_start, unit_char_end, field_char_start, field_char_end)


@dataclass
class Window:
    text: str
    span_maps: list[TextMap] = field(default_factory=list)
    global_start: int | None = None  # for TXT only


@dataclass
class Document:
    path: Path
    kind: str
    original_text: str
    header: list[str] = field(default_factory=list)
    data_header: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    text_col: int | None = None
    token_mode: bool = False
    units: list[Unit] = field(default_factory=list)
    had_bom: bool = False


@dataclass
class Detection:
    label: str
    value: str
    confidence: float
    origin: str
    start: int | None = None  # global TXT char start
    end: int | None = None
    targets: dict[int, list[tuple[int, int]]] = field(default_factory=dict)


@dataclass
class Applied:
    label: str
    action: str
    origin: str
    confidence: float
    replacement: str
    value: str = ''  # excluded from public reports
    source_start: int | None = None
    source_end: int | None = None
    source_rows: list[int] = field(default_factory=list)
