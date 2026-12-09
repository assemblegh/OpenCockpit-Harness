"""RegionFocus-style Coarse-to-Fine Visual Zoom Grounder for Harness v3.

Pure-vision contract:
- Operates strictly on RGB screenshots and normalized coordinates.
- Triggered dynamically by System 2 when an initial full-screen click fails, lands near a
  blacklisted coordinate, or encounters wrist-camera degradation / small dense controls.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image

from mai_client import MaiVlmClient, NormalizedAction


def _sharpen_zoom(crop: Image.Image, scale: float = 2.0) -> Image.Image:
    arr = cv2.cvtColor(np.asarray(crop.convert("RGB")), cv2.COLOR_RGB2BGR)
    up = cv2.resize(arr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(up, (0, 0), sigmaX=1.0)
    sharp = cv2.addWeighted(up, 1.25, blur, -0.25, 0)
    return Image.fromarray(cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB))


class CoarseToFineZoomGrounder:
    """Two-stage coarse-to-fine zoom-in grounding (inspired by RegionFocus & GTA1)."""

    def __init__(self, vlm: MaiVlmClient) -> None:
        self.vlm = vlm

    def ground_zoom_refined(
        self,
        image: Image.Image,
        prompt: str,
        coarse_uv: tuple[float, float],
        hint_text: str = "",
        crop_span_uv: tuple[float, float] = (0.44, 0.46),
        blocked_regions: list[tuple[float, float]] | None = None,
    ) -> tuple[NormalizedAction, dict[str, Any]]:
        """Crop around coarse_uv, upscale 2x with light sharpening, re-ground, and project back."""
        w, h = image.size
        sw, sh = crop_span_uv
        cx, cy = coarse_uv
        u1 = max(0.0, min(1.0 - sw, cx - sw * 0.5))
        v1 = max(0.0, min(1.0 - sh, cy - sh * 0.5))
        u2 = min(1.0, u1 + sw)
        v2 = min(1.0, v1 + sh)

        x1, y1 = int(round(u1 * w)), int(round(v1 * h))
        x2, y2 = int(round(u2 * w)), int(round(v2 * h))
        crop = image.convert("RGB").crop((x1, y1, x2, y2))
        zoomed = _sharpen_zoom(crop, scale=2.0)

        z_hint = (
            "当前为局部放大视图，请精准点击目标控件中心。"
            + (f" {hint_text}" if hint_text else "")
        )
        local_act = self.vlm.predict_action(zoomed, prompt, hint_text=z_hint)
        meta: dict[str, Any] = {
            "zoom_used": True,
            "zoom_box_uv": [round(u1, 4), round(v1, 4), round(u2, 4), round(v2, 4)],
            "local_uv": [round(x, 4) for x in local_act.uv] if local_act.uv else None,
        }

        if local_act.kind in ("click", "long_press") and local_act.uv is not None:
            lu, lv = local_act.uv
            gu = max(0.0, min(1.0, u1 + lu * (u2 - u1)))
            gv = max(0.0, min(1.0, v1 + lv * (v2 - v1)))
            # Guard against landing directly back on a known dead decoy coordinate
            if blocked_regions:
                for bu, bv in blocked_regions:
                    if math.hypot(gu - bu, gv - bv) < 0.025:
                        meta["zoom_hit_blocked"] = True
                        break
            refined = NormalizedAction(
                kind=local_act.kind,
                uv=(gu, gv),
                raw_output=f"<zoom_refined box={meta['zoom_box_uv']} local={meta['local_uv']}> {local_act.raw_output}",
                latency_s=local_act.latency_s,
                parse_attempts=local_act.parse_attempts,
            )
            return refined, meta

        return local_act, meta
