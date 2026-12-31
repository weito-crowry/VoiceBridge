"""Wake word normalization, validation, and command parsing."""
from __future__ import annotations

import re
import threading
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class ParsedCommand:
    action: str
    content: str
    enabled: bool = True
    reading: str = ""


_COMMANDS = {
    "コピー": "copy",
    "貼り付け": "paste",
    "クリア": "clear",
    "取り消し": "undo",
    "停止": "pause",
    "再開": "resume",
    "表示": "show",
}


_DEFAULT_WAKE_WORD = "ハース"


_WAKE_WORD_SEPARATORS = "、，,。！？!?…"


_READING_CONVERTER: Any | None = None


_READING_CONVERTER_LOCK = threading.Lock()


def _reading_converter() -> Any:
    global _READING_CONVERTER
    if _READING_CONVERTER is None:
        with _READING_CONVERTER_LOCK:
            if _READING_CONVERTER is None:
                from pykakasi import kakasi

                _READING_CONVERTER = kakasi()
    return _READING_CONVERTER


def prepare_wake_word_reading() -> None:
    """Load the local reading dictionary before first command processing."""
    _reading_converter()


def _katakana_form(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    converted: list[str] = []
    for character in normalized:
        codepoint = ord(character)
        if 0x3041 <= codepoint <= 0x3096:
            character = chr(codepoint + 0x60)
        elif codepoint in (0x309D, 0x309E):
            character = chr(codepoint + 0x60)
        converted.append(character)
    return "".join(converted)


def normalize_wake_word(value: str) -> str:
    """Convert Japanese text to a normalized katakana reading for comparison."""
    normalized = unicodedata.normalize("NFKC", value)
    pieces = _reading_converter().convert(normalized)
    return _katakana_form("".join(piece["kana"] for piece in pieces))


def validate_wake_words(
    primary: str, aliases: Iterable[str]
) -> tuple[str, list[str]]:
    """Validate names and reject duplicate NFKC surface spellings."""
    if not isinstance(primary, str):
        raise ValueError("ウェイクワード主名称を入力してください")
    normalized_primary = unicodedata.normalize("NFKC", primary).strip()
    if not normalized_primary:
        raise ValueError("ウェイクワード主名称は空にできません")

    normalized_aliases: list[str] = []
    seen: dict[str, str] = {}
    for label, value in [("主名称", normalized_primary), *(("別名", item) for item in aliases)]:
        if not isinstance(value, str):
            raise ValueError(f"ウェイクワード{label}は文字列で指定してください")
        cleaned = unicodedata.normalize("NFKC", value).strip()
        if not cleaned:
            raise ValueError(f"ウェイクワード{label}に空の値があります")
        if any(
            character.isspace()
            or character in _WAKE_WORD_SEPARATORS
            or unicodedata.category(character).startswith("C")
            for character in cleaned
        ):
            raise ValueError(
                f"ウェイクワード{label}には空白、区切り記号、制御文字を使えません"
            )
        # Preserve both hiragana and katakana spellings as explicit entries;
        # matching folds them later, while duplicate validation catches exact
        # names and width variants normalized by NFKC.
        key = unicodedata.normalize("NFKC", cleaned)
        if key in seen:
            raise ValueError(
                f"ウェイクワードが重複しています（{seen[key]} と {label}: {cleaned}）"
            )
        seen[key] = label
        if label == "主名称":
            normalized_primary = cleaned
        else:
            normalized_aliases.append(cleaned)
    return normalized_primary, normalized_aliases


def _source_offset_for_normalized_index(text: str, normalized_index: int) -> int:
    """Map a normalized match offset back to the original text for content removal."""
    candidates = [
        index
        for index in range(len(text) + 1)
        if len(normalize_wake_word(text[:index])) == normalized_index
    ]
    if candidates:
        return candidates[-1]
    before = [
        (len(normalize_wake_word(text[:index])), index)
        for index in range(len(text) + 1)
        if len(normalize_wake_word(text[:index])) < normalized_index
    ]
    return before[-1][1] if before else 0


def _voice_command_pattern(wake_words: Iterable[str]) -> re.Pattern[str]:
    normalized_words = {
        normalize_wake_word(word.strip())
        for word in wake_words
        if isinstance(word, str) and word.strip()
    }
    if not normalized_words:
        normalized_words = {normalize_wake_word(_DEFAULT_WAKE_WORD)}
    alternatives = "|".join(
        re.escape(word) for word in sorted(normalized_words, key=len, reverse=True)
    )
    normalized_commands = {
        normalize_wake_word(phrase) for phrase in _COMMANDS
    }
    command_alternatives = "|".join(
        re.escape(phrase)
        for phrase in sorted(normalized_commands, key=len, reverse=True)
    )
    return re.compile(
        rf"(?:^|[\s、，,。！？!?])(?P<phrase>(?:{alternatives})[、，, ]*"
        rf"(?P<verb>{command_alternatives}))"
        r"[。！？!?…\s]*$"
    )


def parse_voice_command(
    text: str,
    *,
    allow_paste: bool = False,
    wake_words: Iterable[str] | None = None,
) -> ParsedCommand | None:
    """Return a command only when its exact phrase is the utterance or its strict suffix."""
    if wake_words is None:
        wake_words = (_DEFAULT_WAKE_WORD,)
    normalized_text = normalize_wake_word(text)
    match = _voice_command_pattern(wake_words).search(normalized_text)
    if match is None:
        return None
    source_start = _source_offset_for_normalized_index(text, match.start("phrase"))
    content = text[:source_start].rstrip(" \t\u3000、，,。！？!?")
    normalized_commands = {
        normalize_wake_word(phrase): action for phrase, action in _COMMANDS.items()
    }
    action = normalized_commands[match.group("verb")]
    return ParsedCommand(
        action,
        content,
        action != "paste" or allow_paste,
        normalized_text,
    )
