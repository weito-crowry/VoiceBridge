from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voicebridge.windows import (  # noqa: E402
    is_paste_target_window,
    is_window_valid,
    parse_hotkey,
    restore_foreground_window,
)


class HotkeyParsingTests(unittest.TestCase):
    def test_default_shortcut_maps_to_control_alt_and_letter(self) -> None:
        self.assertEqual(parse_hotkey("Ctrl+Alt+C"), (0x0002 | 0x0001, ord("C")))

    def test_function_keys_can_be_configured(self) -> None:
        self.assertEqual(parse_hotkey("Shift+F12"), (0x0004, 0x7B))

    def test_missing_modifier_or_unknown_key_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_hotkey("C")
        with self.assertRaises(ValueError):
            parse_hotkey("Ctrl+NotAKey")


class PasteWindowFilterTests(unittest.TestCase):
    def test_invalid_hwnd_is_rejected_without_activation(self) -> None:
        if sys.platform != "win32":
            self.skipTest("Win32 HWND validation is only available on Windows")
        self.assertFalse(is_window_valid(-1))
        self.assertFalse(is_paste_target_window(-1))
        self.assertFalse(restore_foreground_window(-1))

    def test_current_process_and_shell_tray_windows_are_not_targets(self) -> None:
        with patch("voicebridge.windows.top_level_window", return_value=101):
            with patch("voicebridge.windows.is_window_valid", return_value=True):
                with patch("voicebridge.windows.is_current_process_window", return_value=True):
                    with patch("voicebridge.windows.is_ignored_foreground_window", return_value=False):
                        self.assertFalse(is_paste_target_window(101))
                with patch("voicebridge.windows.is_current_process_window", return_value=False):
                    with patch("voicebridge.windows.is_ignored_foreground_window", return_value=True):
                        self.assertFalse(is_paste_target_window(101))


if __name__ == "__main__":
    unittest.main()
