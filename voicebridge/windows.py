from __future__ import annotations

import os
import threading
from collections.abc import Callable

if os.name == "nt":
    import ctypes
    from ctypes import wintypes


_MODIFIERS = {
    "CTRL": 0x0002,
    "CONTROL": 0x0002,
    "ALT": 0x0001,
    "SHIFT": 0x0004,
    "WIN": 0x0008,
    "WINDOWS": 0x0008,
}
_SPECIAL_KEYS = {
    "SPACE": 0x20,
    "TAB": 0x09,
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "ENTER": 0x0D,
    "RETURN": 0x0D,
    "DELETE": 0x2E,
    "INSERT": 0x2D,
    "HOME": 0x24,
    "END": 0x23,
    "UP": 0x26,
    "DOWN": 0x28,
    "LEFT": 0x25,
    "RIGHT": 0x27,
}
_IGNORED_FOREGROUND_CLASSES = {
    "#32768",  # system menu
    "Progman",
    "WorkerW",
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "NotifyIconOverflowWindow",
    "tooltips_class32",
}


def parse_hotkey(value: str) -> tuple[int, int]:
    parts = [part.strip().upper() for part in value.split("+") if part.strip()]
    if len(parts) < 2:
        raise ValueError("ホットキーは Ctrl+Alt+C のように修飾キーとキーを指定してください")
    modifiers = 0
    for part in parts[:-1]:
        if part not in _MODIFIERS:
            raise ValueError(f"未対応の修飾キー: {part}")
        modifiers |= _MODIFIERS[part]
    key = parts[-1]
    if len(key) == 1 and key.isascii() and key.isalnum():
        virtual_key = ord(key)
    elif key in _SPECIAL_KEYS:
        virtual_key = _SPECIAL_KEYS[key]
    elif key.startswith("F") and key[1:].isdigit() and 1 <= int(key[1:]) <= 24:
        virtual_key = 0x70 + int(key[1:]) - 1
    else:
        raise ValueError(f"未対応のキー: {key}")
    return modifiers, virtual_key


def foreground_window() -> int | None:
    if os.name != "nt":
        return None
    get_window = ctypes.windll.user32.GetForegroundWindow
    get_window.restype = wintypes.HWND
    handle = get_window()
    return int(handle) if handle else None


def is_window_valid(handle: int | None) -> bool:
    if os.name != "nt" or not handle:
        return False
    is_window = ctypes.windll.user32.IsWindow
    is_window.argtypes = (wintypes.HWND,)
    is_window.restype = wintypes.BOOL
    return bool(is_window(wintypes.HWND(handle)))


def top_level_window(handle: int | None) -> int | None:
    if not is_window_valid(handle):
        return None
    get_ancestor = ctypes.windll.user32.GetAncestor
    get_ancestor.argtypes = (wintypes.HWND, wintypes.UINT)
    get_ancestor.restype = wintypes.HWND
    ancestor = get_ancestor(wintypes.HWND(handle), 2)  # GA_ROOT
    return int(ancestor) if ancestor else handle


def is_current_process_window(handle: int | None) -> bool:
    if os.name != "nt" or not handle:
        return False
    process_id = wintypes.DWORD()
    get_process = ctypes.windll.user32.GetWindowThreadProcessId
    get_process.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    get_process.restype = wintypes.DWORD
    get_process(wintypes.HWND(handle), ctypes.byref(process_id))
    return int(process_id.value) == os.getpid()


def window_class_name(handle: int | None) -> str | None:
    handle = top_level_window(handle)
    if not handle:
        return None
    buffer = ctypes.create_unicode_buffer(256)
    get_class = ctypes.windll.user32.GetClassNameW
    get_class.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    get_class.restype = ctypes.c_int
    length = get_class(wintypes.HWND(handle), buffer, len(buffer))
    return buffer.value if length else None


def is_ignored_foreground_window(handle: int | None) -> bool:
    class_name = window_class_name(handle)
    return class_name in _IGNORED_FOREGROUND_CLASSES if class_name else True


def is_paste_target_window(handle: int | None) -> bool:
    handle = top_level_window(handle)
    return bool(
        handle
        and not is_current_process_window(handle)
        and not is_ignored_foreground_window(handle)
    )


def window_title(handle: int | None) -> str | None:
    handle = top_level_window(handle)
    if not handle:
        return None
    user32 = ctypes.windll.user32
    hwnd = wintypes.HWND(handle)
    get_length = user32.GetWindowTextLengthW
    get_length.argtypes = (wintypes.HWND,)
    get_length.restype = ctypes.c_int
    capacity = max(2, get_length(hwnd) + 1)
    buffer = ctypes.create_unicode_buffer(capacity)
    get_text = user32.GetWindowTextW
    get_text.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    get_text.restype = ctypes.c_int
    if get_text(hwnd, buffer, capacity) <= 0:
        return None
    return buffer.value.strip() or None


def restore_foreground_window(handle: int | None) -> bool:
    """Restore and activate a valid external target without moving its caret."""
    handle = top_level_window(handle)
    if not is_paste_target_window(handle):
        return False
    if foreground_window() == handle:
        return True

    user32 = ctypes.windll.user32
    hwnd = wintypes.HWND(handle)
    is_iconic = user32.IsIconic
    is_iconic.argtypes = (wintypes.HWND,)
    is_iconic.restype = wintypes.BOOL
    if is_iconic(hwnd):
        show_window = user32.ShowWindow
        show_window.argtypes = (wintypes.HWND, ctypes.c_int)
        show_window.restype = wintypes.BOOL
        show_window(hwnd, 9)  # SW_RESTORE

    bring_to_top = user32.BringWindowToTop
    bring_to_top.argtypes = (wintypes.HWND,)
    bring_to_top.restype = wintypes.BOOL
    set_foreground = user32.SetForegroundWindow
    set_foreground.argtypes = (wintypes.HWND,)
    set_foreground.restype = wintypes.BOOL
    bring_to_top(hwnd)
    set_foreground(hwnd)
    return foreground_window() == handle


class HotkeyListener:
    """Register global shortcuts on a dedicated Win32 message-loop thread."""

    def __init__(
        self,
        hotkeys: dict[str, str],
        on_press: Callable[[str, int | None], None],
        on_status: Callable[[str, bool, str], None] | None = None,
    ) -> None:
        self.hotkeys = dict(hotkeys)
        self.on_press = on_press
        self.on_status = on_status or (lambda _action, _ok, _message: None)
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._ready = threading.Event()
        self._running = False

    def start(self) -> None:
        if os.name != "nt":
            raise OSError("Windows のグローバルホットキーは Windows 上でのみ使用できます")
        if self._thread is not None and self._thread.is_alive():
            return
        self._running = True
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="Haas hotkeys", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.0)

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        user32.GetForegroundWindow.restype = wintypes.HWND
        self._thread_id = int(kernel32.GetCurrentThreadId())
        registered: dict[int, str] = {}
        for hotkey_id, (action, shortcut) in enumerate(self.hotkeys.items(), start=1):
            try:
                modifiers, virtual_key = parse_hotkey(shortcut)
            except ValueError as exc:
                self.on_status(action, False, str(exc))
                continue
            ok = bool(user32.RegisterHotKey(None, hotkey_id, modifiers | 0x4000, virtual_key))
            if ok:
                registered[hotkey_id] = action
                self.on_status(action, True, shortcut)
            else:
                self.on_status(action, False, f"{shortcut} は他のアプリが使用中です")
        self._ready.set()
        message = wintypes.MSG()
        while self._running:
            result = user32.GetMessageW(ctypes.byref(message), None, 0, 0)
            if result <= 0:
                break
            if message.message == 0x0312:
                action = registered.get(int(message.wParam))
                if action:
                    handle = user32.GetForegroundWindow()
                    self.on_press(action, int(handle) if handle else None)
        for hotkey_id in registered:
            user32.UnregisterHotKey(None, hotkey_id)
        self._ready.set()

    def stop(self, *, join_timeout: float = 2.0) -> None:
        self._running = False
        if os.name == "nt" and self._thread_id is not None:
            ctypes.windll.user32.PostThreadMessageW(self._thread_id, 0x0012, 0, 0)
        if self._thread is not None:
            self._thread.join(join_timeout)
            self._thread = None
        self._thread_id = None


def send_ctrl_v() -> bool:
    """Inject one Ctrl+V key sequence; caller keeps its source text for recovery."""
    if os.name != "nt":
        return False

    class KeyInput(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class MouseInput(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class InputUnion(ctypes.Union):
        # INPUT is sized for its largest union member, MOUSEINPUT, even when
        # this caller only injects keyboard events.
        _fields_ = [("mi", MouseInput), ("ki", KeyInput)]

    class Input(ctypes.Structure):
        _anonymous_ = ("data",)
        _fields_ = [("type", wintypes.DWORD), ("data", InputUnion)]

    key_up = 0x0002
    sequence = ((0x11, 0), (0x56, 0), (0x56, key_up), (0x11, key_up))
    inputs = (Input * len(sequence))(
        *(Input(type=1, ki=KeyInput(wVk=key, dwFlags=flags)) for key, flags in sequence)
    )
    send_input = ctypes.windll.user32.SendInput
    send_input.argtypes = (wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int)
    send_input.restype = wintypes.UINT
    sent = send_input(len(sequence), inputs, ctypes.sizeof(Input))
    return int(sent) == len(sequence)
