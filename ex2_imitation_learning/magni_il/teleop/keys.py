"""Keyboard bindings for the MuJoCo passive viewer.

Constraints that shaped this key map (verified against MuJoCo's ``simulate``):

* The viewer's ``key_callback`` fires on key **press only** (no repeat, no
  release), so driving uses *latched set-points* changed by discrete presses.
* Almost every letter and the digits 0-5 already toggle viewer options, so we
  only use keys that are free in passive mode: arrows, Space, Enter, Backspace
  and the digits 6-9. These are at the same physical position on all common
  layouts (QWERTY, QWERTZ, AZERTY), unlike punctuation keys.
* Backspace is also the viewer's own *Reset* shortcut; the environment detects
  that reset and restarts the episode cleanly, so both paths agree.
"""
from __future__ import annotations

from enum import Enum, IntEnum


class Key(IntEnum):
    """GLFW key codes (layout-independent physical keys)."""

    SPACE = 32
    DIGIT_6 = 54
    DIGIT_7 = 55
    DIGIT_8 = 56
    DIGIT_9 = 57
    ENTER = 257
    BACKSPACE = 259
    RIGHT = 262
    LEFT = 263
    DOWN = 264
    UP = 265


class Command(Enum):
    FASTER = "forward speed +"
    SLOWER = "forward speed -"
    TURN_LEFT = "turn left (+w)"
    TURN_RIGHT = "turn right (-w)"
    STOP = "stop robot (v = w = 0)"
    RESET_EPISODE = "restart episode (same layout, same start)"
    NEXT_SCENARIO = "next layout"
    NEW_START = "same layout, new start pose / target"
    RECORD_START = "START recording"
    RECORD_STOP = "STOP recording and save"
    RECORD_DISCARD = "discard current recording"


DRIVE_COMMANDS = frozenset({Command.FASTER, Command.SLOWER, Command.TURN_LEFT, Command.TURN_RIGHT,
                            Command.STOP})
EPISODE_COMMANDS = frozenset({Command.RESET_EPISODE, Command.NEXT_SCENARIO, Command.NEW_START,
                              Command.RECORD_START, Command.RECORD_STOP, Command.RECORD_DISCARD})

_KEY_LABEL = {
    Key.UP: "Up", Key.DOWN: "Down", Key.LEFT: "Left", Key.RIGHT: "Right", Key.SPACE: "Space",
    Key.ENTER: "Enter", Key.BACKSPACE: "Backspace", Key.DIGIT_6: "6", Key.DIGIT_7: "7",
    Key.DIGIT_8: "8", Key.DIGIT_9: "9",
}


class KeyMap:
    """Maps GLFW key codes to :class:`Command` values."""

    TELEOP = {
        Key.UP: Command.FASTER,
        Key.DOWN: Command.SLOWER,
        Key.LEFT: Command.TURN_LEFT,
        Key.RIGHT: Command.TURN_RIGHT,
        Key.SPACE: Command.STOP,
        Key.BACKSPACE: Command.RESET_EPISODE,
        Key.ENTER: Command.NEXT_SCENARIO,
        Key.DIGIT_6: Command.RECORD_START,
        Key.DIGIT_7: Command.RECORD_STOP,
        Key.DIGIT_8: Command.RECORD_DISCARD,
        Key.DIGIT_9: Command.NEW_START,
    }

    def __init__(self, bindings: dict[Key, Command]) -> None:
        self.bindings = dict(bindings)

    @classmethod
    def teleop(cls) -> "KeyMap":
        return cls(cls.TELEOP)

    def lookup(self, keycode: int) -> Command | None:
        try:
            return self.bindings.get(Key(keycode))
        except ValueError:
            return None

    def help_lines(self) -> list[tuple[str, str]]:
        return [(_KEY_LABEL[k], c.value) for k, c in self.bindings.items()]
