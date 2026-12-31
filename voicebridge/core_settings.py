"""User setting defaults and JSON compatibility."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .core_commands import _DEFAULT_WAKE_WORD, validate_wake_words


@dataclass
class Settings:
    model_dir: str = field(
        default_factory=lambda: os.environ.get(
            "HAAS_ASR_MODEL_DIR", "models/Haas-ja-v1.5-int8"
        )
    )
    vad_model: str = "models/silero_vad.onnx"
    input_device: int | None = None
    voice_commands_enabled: bool = True
    allow_voice_paste: bool = False
    wake_word_primary: str = _DEFAULT_WAKE_WORD
    wake_word_aliases: list[str] = field(default_factory=list)
    asr_threads: int = 2
    vad_threshold: float = 0.5
    end_silence_ms: int = 800
    hotkeys: dict[str, str] = field(
        default_factory=lambda: {
            "copy": "Ctrl+Alt+C",
            "paste": "Ctrl+Alt+V",
            "clear": "Ctrl+Alt+X",
            "undo": "Ctrl+Alt+Z",
            "toggle_capture": "Ctrl+Alt+M",
            "show": "Ctrl+Alt+B",
        }
    )

    @property
    def wake_words(self) -> tuple[str, ...]:
        return (self.wake_word_primary, *self.wake_word_aliases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_dir": self.model_dir,
            "vad_model": self.vad_model,
            "input_device": self.input_device,
            "voice_commands_enabled": self.voice_commands_enabled,
            "allow_voice_paste": self.allow_voice_paste,
            "wake_word_primary": self.wake_word_primary,
            "wake_word_aliases": list(self.wake_word_aliases),
            "asr_threads": self.asr_threads,
            "vad_threshold": self.vad_threshold,
            "end_silence_ms": self.end_silence_ms,
            "hotkeys": dict(self.hotkeys),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Settings:
        defaults = cls()
        hotkeys = dict(defaults.hotkeys)
        raw_hotkeys = data.get("hotkeys", {})
        if isinstance(raw_hotkeys, dict):
            for action in hotkeys:
                if isinstance(raw_hotkeys.get(action), str):
                    hotkeys[action] = raw_hotkeys[action]
        device = data.get("input_device")
        raw_threshold = data.get("vad_threshold", defaults.vad_threshold)
        threshold = (
            float(raw_threshold)
            if isinstance(raw_threshold, (int, float))
            and not isinstance(raw_threshold, bool)
            and math.isfinite(float(raw_threshold))
            and 0.1 <= float(raw_threshold) <= 0.9
            else defaults.vad_threshold
        )
        raw_silence = data.get("end_silence_ms", defaults.end_silence_ms)
        end_silence_ms = (
            int(raw_silence)
            if isinstance(raw_silence, int)
            and not isinstance(raw_silence, bool)
            and 160 <= raw_silence <= 3000
            else defaults.end_silence_ms
        )
        raw_primary = data.get("wake_word_primary", defaults.wake_word_primary)
        raw_aliases = data.get("wake_word_aliases", defaults.wake_word_aliases)
        try:
            if not isinstance(raw_aliases, list):
                raise ValueError("別名一覧は配列で指定してください")
            wake_word_primary, wake_word_aliases = validate_wake_words(
                raw_primary, raw_aliases
            )
        except ValueError:
            wake_word_primary = defaults.wake_word_primary
            wake_word_aliases = list(defaults.wake_word_aliases)
        return cls(
            model_dir=str(data.get("model_dir", defaults.model_dir)),
            vad_model=str(data.get("vad_model", defaults.vad_model)),
            input_device=device if isinstance(device, int) and not isinstance(device, bool) else None,
            voice_commands_enabled=(
                data["voice_commands_enabled"]
                if isinstance(data.get("voice_commands_enabled"), bool)
                else True
            ),
            allow_voice_paste=(
                data["allow_voice_paste"]
                if isinstance(data.get("allow_voice_paste"), bool)
                else False
            ),
            wake_word_primary=wake_word_primary,
            wake_word_aliases=wake_word_aliases,
            asr_threads=2,
            vad_threshold=threshold,
            end_silence_ms=end_silence_ms,
            hotkeys=hotkeys,
        )

    @classmethod
    def load(cls, path: Path) -> Settings:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        except (OSError, json.JSONDecodeError):
            return cls()
        return cls.from_dict(payload if isinstance(payload, dict) else {})

    def save(self, path: Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
