"""Evidence-First Reflection (EFR) & Visual Transition Diff Engine for Harness v3.

Pure-vision contract:
- Consumes ONLY RGB screenshots (PIL.Image) and normalized action coordinates.
- Zero DOM, JS, or simulator state access.

Grounded in 2026 literature:
- Evidence-First Reflection (EFR, Aug 2026): decouple action-induced visual diff extraction from verification.
- VisCritic (Jun 2026): local action-induced visual state transition scoring.
- LGWM (Oct 2026): transition-type consistency verification (local toggle vs pane switch vs full page jump).
- LoopRoute (Nov 2026): perceptual dHash fingerprinting for loop & stagnation detection.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw


@dataclass
class VisualDiffEvidence:
    global_diff_l1: float
    local_click_diff_l1: float
    left_pane_diff_l1: float
    right_pane_diff_l1: float
    changed_pixel_ratio: float
    changed_bbox_uv: tuple[float, float, float, float] | None
    transition_class: str  # no_change | local_widget | pane_switch | full_page_or_theme
    before_dhash: str
    after_dhash: str
    dhash_hamming: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_diff_l1": round(self.global_diff_l1, 3),
            "local_click_diff_l1": round(self.local_click_diff_l1, 3),
            "left_pane_diff_l1": round(self.left_pane_diff_l1, 3),
            "right_pane_diff_l1": round(self.right_pane_diff_l1, 3),
            "changed_pixel_ratio": round(self.changed_pixel_ratio, 4),
            "changed_bbox_uv": [round(x, 4) for x in self.changed_bbox_uv] if self.changed_bbox_uv else None,
            "transition_class": self.transition_class,
            "before_dhash": self.before_dhash,
            "after_dhash": self.after_dhash,
            "dhash_hamming": self.dhash_hamming,
        }


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a fast 64-bit perceptual difference hash excluding the top status bar (v < 0.06)."""
    rgb = np.asarray(image.convert("RGB"))
    h = rgb.shape[0]
    crop = rgb[int(round(0.06 * h)):, :]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return f"{bits:0{hash_size * hash_size // 4}x}"


def hamming_hex(h1: str, h2: str) -> int:
    if not h1 or not h2 or len(h1) != len(h2):
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def denoised_roi_diff_l1(before: Image.Image, after: Image.Image, uv_box: tuple[float, float, float, float]) -> float:
    """Camera-noise-immune excess L1 diff inside a specific ROI box (e.g. dialpad number bar)."""
    a_raw = np.asarray(before.convert("RGB"), dtype=np.float32)
    b_raw = np.asarray(after.convert("RGB").resize(before.size), dtype=np.float32)
    a = cv2.GaussianBlur(a_raw, (5, 5), 1.4)
    b = cv2.GaussianBlur(b_raw, (5, 5), 1.4)
    diff_gray = np.abs(a - b).mean(axis=2)
    h, w = diff_gray.shape[:2]
    y0 = int(round(0.06 * h))
    noise_floor = min(float(np.median(diff_gray[y0:])), 2.5)
    excess = np.maximum(0.0, diff_gray - (noise_floor * 2.4 + 0.6))
    return _box_l1(excess, uv_box)


def _box_l1(diff_map: np.ndarray, uv_box: tuple[float, float, float, float]) -> float:
    h, w = diff_map.shape[:2]
    x1 = max(0, int(round(uv_box[0] * w)))
    y1 = max(0, int(round(uv_box[1] * h)))
    x2 = min(w, int(round(uv_box[2] * w)))
    y2 = min(h, int(round(uv_box[3] * h)))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(diff_map[y1:y2, x1:x2].mean())


def extract_visual_diff(
    before: Image.Image,
    after: Image.Image,
    click_uv: tuple[float, float] | None = None,
) -> VisualDiffEvidence:
    """Extract multi-scale, camera-noise-immune pure-vision transition evidence between frames.

    Applies 5x5 Gaussian denoising + adaptive per-frame median background noise-floor subtraction
    so independent wrist-camera sensor noise (e.g. N(0, 3.0)) never masks physical missed taps.
    """
    a_raw = np.asarray(before.convert("RGB"), dtype=np.float32)
    b_raw = np.asarray(after.convert("RGB").resize(before.size), dtype=np.float32)
    h, w = a_raw.shape[:2]

    # 5x5 Gaussian pre-filter suppresses per-pixel sensor noise by ~5x while preserving UI widgets
    a = cv2.GaussianBlur(a_raw, (5, 5), 1.4)
    b = cv2.GaussianBlur(b_raw, (5, 5), 1.4)

    diff_rgb = np.abs(a - b)
    diff_gray = diff_rgb.mean(axis=2)  # [H, W], 0..255

    # Mask top status bar (v < 0.06) and transient toast pill (v < 0.11, u in [0.28, 0.72])
    y0 = int(round(0.06 * h))
    valid_mask = np.ones((h, w), dtype=bool)
    valid_mask[:y0, :] = False
    valid_mask[y0:int(round(0.105 * h)), int(round(0.28 * w)):int(round(0.72 * w))] = False

    # Adaptive per-frame sensor noise floor (0.0 on clean, ~0.55 on noisy camera frames)
    noise_floor = float(np.median(diff_gray[valid_mask])) if valid_mask.any() else 0.0
    # Subtract noise floor with 3-sigma safety margin (clamped so global theme shifts aren't erased)
    eff_floor = min(noise_floor, 2.5)
    excess = np.maximum(0.0, diff_gray - (eff_floor * 2.4 + 0.6))
    excess[~valid_mask] = 0.0

    global_l1 = float(excess[valid_mask].mean()) if valid_mask.any() else 0.0
    left_l1 = _box_l1(excess, (0.01, 0.07, 0.34, 0.89))
    right_l1 = _box_l1(excess, (0.35, 0.07, 0.99, 0.89))

    if click_uv is not None:
        u, v = click_uv
        local_box = (max(0.0, u - 0.055), max(0.06, v - 0.065), min(1.0, u + 0.055), min(1.0, v + 0.065))
        local_l1 = _box_l1(excess, local_box)
    else:
        local_l1 = global_l1

    # Connected component of meaningfully changed pixels (above noise floor)
    change_bin = (excess > 12.0).astype(np.uint8)
    changed_ratio = float(change_bin[valid_mask].mean()) if valid_mask.any() else 0.0
    changed_bbox_uv: tuple[float, float, float, float] | None = None
    if changed_ratio > 0.0004:
        ys, xs = np.where(change_bin > 0)
        if len(xs) > 0:
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            changed_bbox_uv = (x1 / w, y1 / h, (x2 + 1) / w, (y2 + 1) / h)

    # Classify visual transition type (LGWM-inspired pure-vision taxonomy, noise-calibrated)
    # Note: after 5x5 Gaussian blur + median noise-floor subtraction, dropped clicks give
    # global<=0.01, local<=0.02 even under wrist-camera N(0,3) noise, while tiny 24x24 badges give local>=0.4!
    if global_l1 < 0.08 and local_l1 < 0.15:
        t_class = "no_change"
    elif global_l1 >= 12.0 or changed_ratio >= 0.35:
        t_class = "full_page_or_theme"
    elif right_l1 >= 1.8 or left_l1 >= 3.0 or changed_ratio >= 0.05:
        t_class = "pane_switch"
    else:
        t_class = "local_widget"

    bh = compute_dhash(before)
    ah = compute_dhash(after)
    return VisualDiffEvidence(
        global_diff_l1=global_l1,
        local_click_diff_l1=local_l1,
        left_pane_diff_l1=left_l1,
        right_pane_diff_l1=right_l1,
        changed_pixel_ratio=changed_ratio,
        changed_bbox_uv=changed_bbox_uv,
        transition_class=t_class,
        before_dhash=bh,
        after_dhash=ah,
        dhash_hamming=hamming_hex(bh, ah),
    )


def build_efr_diff_card(
    before: Image.Image,
    after: Image.Image,
    click_uv: tuple[float, float] | None,
    evidence: VisualDiffEvidence,
    out_width: int = 1024,
) -> Image.Image:
    """Build an Evidence-First Reflection side-by-side Before | After zoomed evidence card.

    Left panel: BEFORE crop with green click crosshair.
    Right panel: AFTER crop of the exact same region.
    """
    w, h = before.size
    # Choose focus box: union of click neighborhood and changed_bbox (clamped to reasonable aspect)
    boxes: list[tuple[float, float, float, float]] = []
    if click_uv is not None:
        u, v = click_uv
        boxes.append((max(0.0, u - 0.18), max(0.06, v - 0.16), min(1.0, u + 0.18), min(1.0, v + 0.16)))
    if evidence.changed_bbox_uv is not None:
        cb = evidence.changed_bbox_uv
        # Only union if change is localized (< 50% of screen); otherwise keep click neighborhood
        if (cb[2] - cb[0]) * (cb[3] - cb[1]) < 0.55:
            boxes.append((max(0.0, cb[0] - 0.04), max(0.06, cb[1] - 0.04), min(1.0, cb[2] + 0.04), min(1.0, cb[3] + 0.04)))

    if boxes:
        u1 = min(b[0] for b in boxes)
        v1 = min(b[1] for b in boxes)
        u2 = max(b[2] for b in boxes)
        v2 = max(b[3] for b in boxes)
    else:
        u1, v1, u2, v2 = 0.0, 0.06, 1.0, 0.92

    # Ensure minimum readable crop size
    if u2 - u1 < 0.28:
        cx = 0.5 * (u1 + u2)
        u1, u2 = max(0.0, cx - 0.14), min(1.0, cx + 0.14)
    if v2 - v1 < 0.22:
        cy = 0.5 * (v1 + v2)
        v1, v2 = max(0.06, cy - 0.11), min(1.0, cy + 0.11)

    x1, y1 = int(round(u1 * w)), int(round(v1 * h))
    x2, y2 = int(round(u2 * w)), int(round(v2 * h))
    cb_before = before.convert("RGB").crop((x1, y1, x2, y2))
    cb_after = after.convert("RGB").resize(before.size).crop((x1, y1, x2, y2))

    # Draw green target ring on BEFORE crop
    if click_uv is not None:
        draw = ImageDraw.Draw(cb_before)
        px = int(round(click_uv[0] * w)) - x1
        py = int(round(click_uv[1] * h)) - y1
        if 0 <= px < cb_before.size[0] and 0 <= py < cb_before.size[1]:
            r = 14
            draw.ellipse((px - r, py - r, px + r, py + r), outline=(0, 220, 80), width=4)

    half_w = out_width // 2
    cw, ch = cb_before.size
    scale = half_w / max(1, cw)
    new_h = max(120, min(540, int(round(ch * scale))))
    b_res = cb_before.resize((half_w, new_h), Image.Resampling.BICUBIC)
    a_res = cb_after.resize((half_w, new_h), Image.Resampling.BICUBIC)

    header_h = 34
    card = Image.new("RGB", (half_w * 2 + 8, new_h + header_h), (24, 28, 36))
    card.paste(b_res, (0, header_h))
    card.paste(a_res, (half_w + 8, header_h))
    draw_c = ImageDraw.Draw(card)
    draw_c.rectangle((half_w, 0, half_w + 8, new_h + header_h), fill=(255, 196, 0))
    draw_c.text((12, 8), "BEFORE (Green = Clicked)", fill=(120, 255, 150))
    draw_c.text((half_w + 20, 8), f"AFTER (localDiff={evidence.local_click_diff_l1:.1f})", fill=(255, 220, 120))
    return card


def has_active_accent_near_click(image: Image.Image, click_uv: tuple[float, float]) -> bool:
    """Pure-vision check whether the clicked button neighborhood already exhibits an active UI highlight
    (HMI blue/orange/green accent or selected pill contrast), useful for distinguishing idempotent clicks
    from genuine dead/decoy regions after repeated zero-diff clicks.
    """
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    u, v = click_uv
    x1 = max(0, int(round((u - 0.045) * w)))
    y1 = max(0, int(round((v - 0.035) * h)))
    x2 = min(w, int(round((u + 0.045) * w)))
    y2 = min(h, int(round((v + 0.035) * h)))
    patch = arr[y1:y2, x1:x2]
    if patch.size == 0:
        return False
    r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
    # Selected blue (#0a6bff / #2f7bff), active orange (#ff7a1a / #ff8a1f), active green (#12a83e)
    blue_accent = (b > 165) & ((b - r) > 55)
    orange_accent = (r > 190) & (g > 80) & ((r - b) > 85)
    green_accent = (g > 130) & ((g - r) > 40) & ((g - b) > 30)
    accent_frac = float((blue_accent | orange_accent | green_accent).mean())
    return accent_frac >= 0.08
