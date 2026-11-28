"""Terminal reporting.

Deliberately dependency-free (no rich/textual): the report is a handful of
aligned lines, and adding a rendering library to draw them would be more moving
parts than the feature is worth.

Colour is used only when stdout is a TTY and ``NO_COLOR`` is unset, so piped and
logged output stays plain. Unicode box drawing degrades to ASCII when the stream
cannot encode it.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"


class Palette:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def __call__(self, text: str, *codes: str) -> str:
        if not self.enabled or not codes:
            return text
        return f"{''.join(codes)}{text}{RESET}"


def _supports_unicode(stream) -> bool:
    encoding = getattr(stream, "encoding", None) or "utf-8"
    try:
        "━▸✔".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


@dataclass
class Phase:
    """One timed step of a conversion."""

    name: str
    seconds: float
    detail: str = ""


@dataclass
class Reporter:
    stream = None
    color: bool | None = None
    _phases: list[Phase] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.stream = self.stream or sys.stdout
        if self.color is None:
            self.color = bool(getattr(self.stream, "isatty", lambda: False)()) and not os.environ.get("NO_COLOR")
        self.paint = Palette(self.color)
        self.unicode = _supports_unicode(self.stream)

    # -- primitives ------------------------------------------------------- #
    def line(self, text: str = "") -> None:
        print(text, file=self.stream)

    def rule(self, title: str, width: int = 74) -> None:
        char = "━" if self.unicode else "="
        prefix = f"{char * 2} {title} " if title else ""
        bar = char * max(0, width - len(prefix))
        self.line(self.paint(f"{prefix}{bar}", BOLD))

    def kv(self, rows: list[tuple[str, str]], label_width: int = 12, indent: int = 1) -> None:
        pad = " " * indent
        for label, value in rows:
            self.line(f"{pad}{self.paint(label.ljust(label_width), DIM)} {value}")

    def step(self, tag: str, message: str, detail: str = "", tag_color: str = "") -> None:
        aligned = tag.ljust(5)
        painted = self.paint(aligned, tag_color) if tag_color else aligned
        suffix = f"  {self.paint(detail, DIM)}" if detail else ""
        self.line(f"  {painted} {message}{suffix}")

    def table(self, headers: list[str], rows: list[list[str]], indent: int = 1) -> None:
        widths = [max(len(str(row[i])) for row in ([headers] + rows)) for i in range(len(headers))]
        pad = " " * indent
        head = "  ".join(self.paint(cell.ljust(width), BOLD) for cell, width in zip(headers, widths))
        self.line(f"{pad}{head}")
        for row in rows:
            self.line(pad + "  ".join(str(cell).ljust(width) for cell, width in zip(row, widths)).rstrip())

    def reset(self) -> None:
        """Drop recorded phases, so several conversions can share one Reporter."""
        self._phases.clear()

    # -- phases ----------------------------------------------------------- #
    @contextmanager
    def phase(self, name: str, detail: str = "") -> Iterator[dict[str, str]]:
        """Time a step and print it once it finishes, with an optional late detail."""
        started = time.monotonic()
        slot: dict[str, str] = {"detail": detail}
        try:
            yield slot
        finally:
            elapsed = time.monotonic() - started
            phase = Phase(name, elapsed, slot.get("detail", detail))
            self._phases.append(phase)

    @property
    def phases(self) -> list[Phase]:
        return self._phases

    def phase_table(self) -> None:
        if not self._phases:
            return
        rows = [[p.name, format_duration(p.seconds), p.detail] for p in self._phases]
        self.table(["phase", "time", "detail"], rows)

    # -- closers ---------------------------------------------------------- #
    def done(self, headline: str, extra: list[tuple[str, str]] | None = None) -> None:
        mark = "✔" if self.unicode else "*"
        self.line()
        self.line(f"  {self.paint(mark, '\033[32m')} {self.paint(headline, BOLD)}")
        for label, value in extra or []:
            self.line(f"    {self.paint(label.ljust(8), DIM)} {value}")


def shorten(path) -> str:
    """Path relative to the current directory when possible, for readable reports."""
    from pathlib import Path as _Path

    path = _Path(path)
    try:
        return str(path.resolve().relative_to(_Path.cwd().resolve()))
    except (ValueError, OSError):
        return str(path)


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"
