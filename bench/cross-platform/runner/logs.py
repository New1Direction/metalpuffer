"""Reading MetalPuffer's per-iteration JSONL log (--log).

MetalPuffer formats its log with printf, so a diverged run writes C's nan and inf where JSON has no such tokens, and
a run killed at the wall limit can end mid-line, since the log goes through a stdio buffer that SIGKILL never
flushes. read_jsonl accepts both and nothing else: any other malformed line is an error.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_STRING = re.compile(r'("(?:[^"\\]|\\.)*")')
_NONFINITE = re.compile(r"(?<=[:,\[])(\s*)([+-]?)(nan|inf(?:inity)?)(?=\s*[,}\]])", re.IGNORECASE)


@dataclass(frozen=True)
class JsonlLog:
    records: tuple[dict, ...]
    partial_last_line: bool  # the file ended mid-line: the process was killed before its log was flushed


def _canonical(match: re.Match[str]) -> str:
    space, sign, word = match.groups()
    if word.lower() == "nan":
        return space + "NaN"
    return space + ("-Infinity" if sign == "-" else "Infinity")


def parse_line(line: str) -> dict:
    """One log line as a dict. C's non-finite tokens outside string literals become JSON's NaN and Infinity."""
    pieces = _STRING.split(line)  # odd pieces are string literals, left as they are
    text = "".join(piece if i % 2 else _NONFINITE.sub(_canonical, piece) for i, piece in enumerate(pieces))
    record = json.loads(text)
    if not isinstance(record, dict):
        raise ValueError("not a JSON object")
    return record


def read_jsonl(path: Path) -> JsonlLog:
    lines = path.read_text().split("\n")  # a file ending in a newline gives a last, empty piece
    records: list[dict] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            records.append(parse_line(line))
        except ValueError as err:  # json.JSONDecodeError is a ValueError
            if number == len(lines):  # no newline after it: the write was cut off
                return JsonlLog(tuple(records), True)
            raise ValueError(f"{path}: line {number}: {err}") from err
    return JsonlLog(tuple(records), False)
