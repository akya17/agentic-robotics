#!/usr/bin/env python3
"""Check a gamepad before recording with it (needs pip install pygame).

Lists the connected devices, then shows live what the pad does: the stick
position, the set-point it would give the robot and the commands of the buttons.
No simulator is started.

    python scripts/check_gamepad.py            # Ctrl+C to stop
    python scripts/check_gamepad.py --raw      # also the raw axis / button / hat numbers

Then record with:  python scripts/record_demos.py --operator <name> --gamepad
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magni_il.actions import ActionSpec  # noqa: E402
from magni_il.config import EnvConfig, TeleopConfig  # noqa: E402
from magni_il.teleop.gamepad import GamepadConfig, GamepadInput, PygameBackend, setpoint_limits  # noqa: E402
from magni_il.teleop.keys import DRIVE_COMMANDS, Command  # noqa: E402
from magni_il.teleop.session_api import EpisodeState, SessionStatus  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gamepad-config", type=Path, default=None, help="default: configs/gamepad.yaml")
    p.add_argument("--teleop-config", type=Path, default=None, help="default: configs/teleop.yaml")
    p.add_argument("--raw", action="store_true", help="also show the raw numbers the device reports")
    p.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    args = p.parse_args()

    cfg = GamepadConfig.from_yaml(args.gamepad_config)
    teleop = TeleopConfig.from_yaml(args.teleop_config)
    low, high = setpoint_limits(ActionSpec.from_control(EnvConfig.from_yaml(sensors=False).control), teleop)
    try:
        backend = PygameBackend(cfg)
    except RuntimeError as err:
        raise SystemExit(str(err))
    devices = backend.devices()
    if not devices:
        print("no gamepad or joystick found - connect one and run this again")
    for i, name, standard in devices:
        kind = "standard gamepad" if standard else "NOT a standard gamepad: uses the raw numbers of configs/gamepad.yaml"
        print(f"  [{i}] {name}  ({kind})" + ("   <- used (device: %d)" % i if i == cfg.device else ""))

    pad = GamepadInput(cfg, steps=(teleop.v_step, teleop.w_step), limits=(low, high), backend=backend)
    setpoint = np.zeros(2)
    sent: list[str] = []

    def status() -> SessionStatus:
        return SessionStatus(EpisodeState.READY, "-", "", 0.0, 0.0, setpoint.copy(), setpoint.copy())

    def send(command: Command) -> None:  # a latched set-point like your controller's
        nonlocal setpoint
        step = {Command.FASTER: (teleop.v_step, 0.0), Command.SLOWER: (-teleop.v_step, 0.0),
                Command.TURN_LEFT: (0.0, teleop.w_step), Command.TURN_RIGHT: (0.0, -teleop.w_step)}
        if command == Command.STOP:
            setpoint = np.zeros(2)
        elif command in step:
            setpoint = np.round(np.clip(setpoint + step[command], low, high), 6)
        if command not in DRIVE_COMMANDS or command == Command.STOP:
            sent.append(command.name.lower())

    print("move the stick and press buttons (Ctrl+C to stop)\n")
    end = None if args.seconds is None else time.monotonic() + args.seconds
    try:
        while end is None or time.monotonic() < end:
            pad.poll(status, send)
            for note in pad.take_notes():
                print(f"\n{note}")
            state = backend.read() if pad.connected else None
            line = "(no gamepad)"
            if state is not None:
                axes = " ".join(f"{k} {v:+.2f}" for k, v in state.axes.items() if k in (cfg.drive_axis, cfg.turn_axis))
                line = (f"{axes} | set-point v {setpoint[0]:+.2f} w {setpoint[1]:+.2f} | "
                        f"pressed: {', '.join(sorted(state.pressed)) or '-'}")
                if sent:
                    line += f" | sent: {', '.join(sent[-3:])}"
                if args.raw:
                    axes_raw, buttons_raw, hats = backend.raw_values()
                    line += f" | raw axes {axes_raw} buttons {buttons_raw} hats {hats}"
            print("\r" + line.ljust(140)[:240], end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    print()
    pad.close()


if __name__ == "__main__":
    main()
