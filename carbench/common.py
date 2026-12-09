"""Shared constants, control description rules, and wrist-camera degradation for car HMI."""
from __future__ import annotations

import re
import cv2
import numpy as np

STAGE_W, STAGE_H = 1920, 1200
FEED_W, FEED_H = 1280, 800
FEED = (FEED_W, FEED_H)

STEP_MAP = {"温度加": "调高", "温度减": "调低", "风量加": "调大", "风量减": "调小"}

# 4 strictly held-out evaluation pages (never used in SFT training screens)
HELDOUT_SCREENS = frozenset({
    "settings_secure_sentry",
    "settings_assistant_timbre",
    "phone_recent",
    "nav_route",
})


def describe(cid: str, n: str) -> str | None:
    """Plain Chinese control description matching shared carbench/run_bench.py."""
    if re.fullmatch(r"[a-z_]+", n) or not n:
        return None
    if m := re.fullmatch(r"拨号(.)", n):
        return f"拨号键盘上的“{m[1]}”键"
    if m := re.fullmatch(r"(.+?)(温度|风量)(加|减)", n):
        return f"{m[1]}{m[2]}的{STEP_MAP[m[2] + m[3]]}按钮"
    if cid.startswith("set.cat."):
        return f"设置左侧菜单里的“{n}”"
    if m := re.fullmatch(r"(音乐|电话)/(.+)", n):
        return f"{m[1]}页面的“{m[2]}”标签"
    if cid.startswith("set.sub."):
        return f"设置左侧菜单里的“{n.split('/', 1)[1]}”"
    pre = {
        "应用": "“{}”应用图标",
        "曲目": "列表里的“{}”",
        "联系人": "通讯录里的“{}”",
        "最近通话": "最近通话里的“{}”",
        "目的地": "目的地列表里的“{}”",
        "路线": "路线选项“{}”",
        "壁纸": "壁纸“{}”",
    }
    if m := re.fullmatch(r"(.+?):(.+)", n):
        if m[1] in pre:
            return pre[m[1]].format(m[2])
        if m[2].isdigit():
            return f"“{m[1]}”的第{m[2]}个色块"
        return f"“{m[1]}”一栏的“{m[2]}”"
    if cid.startswith("set.") and cid.count(".") == 1:
        return f"“{n}”滑条"
    return f"“{n}”按钮"


def is_icon_only(cid: str, n: str) -> bool:
    """Whether the control is an icon-only button (no visible Chinese label on the control)."""
    if cid.startswith(("quick.", "media.", "dock.")):
        if cid in ("dock.temp", "dock.winup", "dock.mirror", "dock.nap"):
            return False
        return True
    if cid.startswith(("clim.seat.", "clim.mode.", "clim.rmode.", "clim.wheel")):
        return True
    if cid.endswith((".up", ".down")) and cid.startswith("clim."):
        return True
    if cid in ("music.prev", "music.play", "music.next", "music.fav", "phone.call", "nav.locate", "nav.zoomin", "nav.zoomout", "nav.search.back", "call.hangup"):
        return True
    if cid.startswith("set.amb_color."):
        return True
    return False


def where(box: list[int]) -> str:
    """Rough spatial description of a control box in stage coordinates."""
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    col = "左" if cx < STAGE_W / 3 else "右" if cx > 2 * STAGE_W / 3 else "中"
    if cy > 1075:
        return f"屏幕最下面一排的{'左边' if cx < STAGE_W / 3 else '右边' if cx > 2 * STAGE_W / 3 else '中间'}"
    row = "上" if cy < STAGE_H / 3 else "下" if cy > 2 * STAGE_H / 3 else "中"
    return "屏幕正中" if row == col == "中" else f"屏幕{col}{row}方" if row != "中" else f"屏幕{col}侧中部"


def inside(px: float, py: float, b: list[int]) -> bool:
    return b[0] <= px <= b[0] + b[2] and b[1] <= py <= b[1] + b[3]


def camera_degrade_eval(img_bgr: np.ndarray, seed: int) -> np.ndarray:
    """Exact wrist-camera rectified degradation from shared carbench/run_bench.py."""
    rng = np.random.default_rng(seed)
    small = cv2.resize(img_bgr, (1200, 750), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 0.9)
    small = np.clip(
        small.astype(np.float32) * 0.82 + 22.0 + rng.normal(0.0, 3.0, small.shape),
        0,
        255,
    ).astype(np.uint8)
    _, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return cv2.resize(cv2.imdecode(jpg, cv2.IMREAD_COLOR), FEED, interpolation=cv2.INTER_CUBIC)


def camera_augment_train(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomized wrist-camera augmentation for training robustness."""
    w_s = int(rng.integers(1080, 1240))
    h_s = int(round(w_s * 800 / 1280))
    small = cv2.resize(img_bgr, (w_s, h_s), interpolation=cv2.INTER_AREA)
    sigma = float(rng.uniform(0.5, 1.3))
    small = cv2.GaussianBlur(small, (0, 0), sigma)
    alpha = float(rng.uniform(0.75, 0.95))
    beta = float(rng.uniform(8.0, 30.0))
    noise_std = float(rng.uniform(1.5, 5.0))
    # slight channel color cast
    tint = rng.uniform(0.95, 1.05, size=(1, 1, 3)).astype(np.float32)
    out = small.astype(np.float32) * alpha * tint + beta + rng.normal(0.0, noise_std, small.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    quality = int(rng.integers(68, 88))
    _, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.resize(cv2.imdecode(jpg, cv2.IMREAD_COLOR), FEED, interpolation=cv2.INTER_CUBIC)
