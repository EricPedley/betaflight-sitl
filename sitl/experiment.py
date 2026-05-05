"""
Programmatic experiment harness primitives:
  - ScriptedRcSource: a callable (t) -> 16 RC channel values, drives the sim headlessly.
  - ExperimentRecorder: collects per-step state, dumps to .npz at end of run.

Used by experiments/run_step.py (top-level repo) to characterise step responses
without a gamepad or browser viewer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np


RC_NEUTRAL = 1500
RC_MIN = 1000
RC_MAX = 2000
NUM_CHANNELS = 16


@dataclass
class StepSpec:
    channel: int           # 0-indexed channel to step
    t_start: float         # seconds from arm
    low: int               # PWM value before t_start
    high: int              # PWM value after t_start


class ScriptedRcSource:
    """
    Time-driven RC channel generator. Holds a baseline of 16 channel values
    (defaults: throttle=1000, others=1500, AUX1=1000 disarmed) and applies a
    list of StepSpec overlays at their t_start. If `arm_at` is set, AUX1 (idx 4)
    flips to 2000 at that time.
    """

    THROTTLE_CH = 2
    ARM_CH = 4   # AUX1

    def __init__(
        self,
        baseline: Optional[Sequence[int]] = None,
        steps: Optional[Sequence[StepSpec]] = None,
        arm_at: Optional[float] = None,
    ):
        if baseline is None:
            baseline = [RC_NEUTRAL] * NUM_CHANNELS
            baseline[self.THROTTLE_CH] = RC_MIN
            baseline[self.ARM_CH] = RC_MIN
        assert len(baseline) == NUM_CHANNELS
        self._baseline = list(baseline)
        self._steps = list(steps or [])
        self._arm_at = arm_at

    def __call__(self, t: float) -> list[int]:
        out = list(self._baseline)
        if self._arm_at is not None and t >= self._arm_at:
            out[self.ARM_CH] = RC_MAX
        for s in self._steps:
            out[s.channel] = s.high if t >= s.t_start else s.low
        return out


@dataclass
class ExperimentRecorder:
    """In-memory ring of per-step samples. Dump via `save(path)` -> .npz."""

    _t: list[float] = field(default_factory=list)
    _motor_cmd: list[np.ndarray] = field(default_factory=list)   # 4-vec, [0,1] from FW
    _rotor_rpm: list[np.ndarray] = field(default_factory=list)   # 4-vec, sim ground truth
    _ang_vel: list[np.ndarray] = field(default_factory=list)     # 3-vec, body, rad/s
    _quat: list[np.ndarray] = field(default_factory=list)        # 4-vec, (w,x,y,z)
    _position: list[np.ndarray] = field(default_factory=list)    # 3-vec, world
    _rc: list[np.ndarray] = field(default_factory=list)          # 16-vec PWM values

    def record(
        self,
        t: float,
        motor_cmd: Sequence[float],
        rotor_rpm: Sequence[float],
        ang_vel: Sequence[float],
        quat: Sequence[float],
        position: Sequence[float],
        rc: Sequence[int],
    ) -> None:
        self._t.append(float(t))
        self._motor_cmd.append(np.asarray(motor_cmd, dtype=np.float32))
        self._rotor_rpm.append(np.asarray(rotor_rpm, dtype=np.float32))
        self._ang_vel.append(np.asarray(ang_vel, dtype=np.float32))
        self._quat.append(np.asarray(quat, dtype=np.float32))
        self._position.append(np.asarray(position, dtype=np.float32))
        self._rc.append(np.asarray(rc, dtype=np.int16))

    def save(self, path: str) -> None:
        np.savez(
            path,
            t=np.asarray(self._t, dtype=np.float64),
            motor_cmd=np.stack(self._motor_cmd) if self._motor_cmd else np.zeros((0, 4), np.float32),
            rotor_rpm=np.stack(self._rotor_rpm) if self._rotor_rpm else np.zeros((0, 4), np.float32),
            ang_vel=np.stack(self._ang_vel) if self._ang_vel else np.zeros((0, 3), np.float32),
            quat=np.stack(self._quat) if self._quat else np.zeros((0, 4), np.float32),
            position=np.stack(self._position) if self._position else np.zeros((0, 3), np.float32),
            rc=np.stack(self._rc) if self._rc else np.zeros((0, NUM_CHANNELS), np.int16),
        )


PinMode = str  # "off" | "kinematics" | "full"

RcCallable = Callable[[float], Sequence[int]]
