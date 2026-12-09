"""Sim-to-Real Physical Robotic Arm Device Template for OpenCockpit-Harness.

Demonstrates how to deploy `VisualHarnessV3` onto a real wrist-mounted camera + robotic arm
(e.g., AgileX PiPER 6-DOF arm) by implementing ONLY the `Device` abstract interface.
Zero changes to the pure-vision closed-loop harness (planner, EFR diff, zoom grounder, router) are needed.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from device import Device


@dataclass
class ScreenCalibration:
    """Four-corner camera-to-screen homography + physical screen geometry in arm base frame."""
    # Four screen corners in raw camera pixels: [top_left, top_right, bottom_right, bottom_left]
    camera_corners_px: np.ndarray  # shape (4, 2), float32
    # Corresponding 3D plane anchors (meters) in robotic arm base frame: origin (TL), +X (TR), +Y (BL)
    arm_origin_xyz: tuple[float, float, float]
    arm_x_axis_vec: tuple[float, float, float]  # vector TL -> TR
    arm_y_axis_vec: tuple[float, float, float]  # vector TL -> BL
    screen_normal_vec: tuple[float, float, float]  # unit outward normal from screen surface
    hover_offset_m: float = 0.035
    press_depth_m: float = 0.004
    rectified_size: tuple[int, int] = (1280, 800)


class PhysicalArmDevice(Device):
    """Drop-in `Device` adapter for real camera + robotic manipulator touchscreen operation."""

    def __init__(
        self,
        calib: ScreenCalibration,
        capture_bgr_fn: Callable[[], np.ndarray],
        move_to_xyz_fn: Callable[[float, float, float], None],
        settle_s: float = 0.35,
    ) -> None:
        self.calib = calib
        self.capture_bgr_fn = capture_bgr_fn
        self.move_to_xyz_fn = move_to_xyz_fn
        self.settle_s = settle_s

        w, h = calib.rectified_size
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        self._H = cv2.getPerspectiveTransform(calib.camera_corners_px.astype(np.float32), dst)

    def _uv_to_arm_xyz(self, u: float, v: float, offset_normal_m: float) -> tuple[float, float, float]:
        o = np.array(self.calib.arm_origin_xyz, dtype=np.float64)
        vx = np.array(self.calib.arm_x_axis_vec, dtype=np.float64)
        vy = np.array(self.calib.arm_y_axis_vec, dtype=np.float64)
        n = np.array(self.calib.screen_normal_vec, dtype=np.float64)
        p = o + u * vx + v * vy + offset_normal_m * n
        return (float(p[0]), float(p[1]), float(p[2]))

    def screenshot(self) -> Image.Image:
        raw_bgr = self.capture_bgr_fn()
        rect_bgr = cv2.warpPerspective(raw_bgr, self._H, self.calib.rectified_size, flags=cv2.INTER_CUBIC)
        return Image.fromarray(cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB))

    def click(self, u: float, v: float) -> None:
        hover_xyz = self._uv_to_arm_xyz(u, v, self.calib.hover_offset_m)
        touch_xyz = self._uv_to_arm_xyz(u, v, -self.calib.press_depth_m)
        self.move_to_xyz_fn(*hover_xyz)
        self.move_to_xyz_fn(*touch_xyz)
        time.sleep(0.08)
        self.move_to_xyz_fn(*hover_xyz)
        time.sleep(self.settle_s)

    def long_press(self, u: float, v: float, duration_ms: int = 600) -> None:
        hover_xyz = self._uv_to_arm_xyz(u, v, self.calib.hover_offset_m)
        touch_xyz = self._uv_to_arm_xyz(u, v, -self.calib.press_depth_m)
        self.move_to_xyz_fn(*hover_xyz)
        self.move_to_xyz_fn(*touch_xyz)
        time.sleep(duration_ms / 1000.0)
        self.move_to_xyz_fn(*hover_xyz)
        time.sleep(self.settle_s)

    def swipe(self, u1: float, v1: float, u2: float, v2: float, steps: int = 8) -> None:
        self.move_to_xyz_fn(*self._uv_to_arm_xyz(u1, v1, self.calib.hover_offset_m))
        for i in range(steps + 1):
            t = i / max(1, steps)
            u = u1 + t * (u2 - u1)
            v = v1 + t * (v2 - v1)
            self.move_to_xyz_fn(*self._uv_to_arm_xyz(u, v, -self.calib.press_depth_m))
        self.move_to_xyz_fn(*self._uv_to_arm_xyz(u2, v2, self.calib.hover_offset_m))
        time.sleep(self.settle_s)
