"""Device protocol, ChromiumBrowserDevice, PerturbedDeviceWrapper, and isolated JudgeChannel.

Strict isolation guarantee:
- The visual harness ONLY receives a `Device` handle (screenshot RGB + touch/key actions).
- The `JudgeChannel` is held exclusively by the evaluation runner to preset initial state,
  snapshot `window.hmi.S` truth after each step, and read perturbation audit records.
"""
from __future__ import annotations

import copy
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carbench"))
from common import FEED_H, FEED_W, camera_degrade_eval  # noqa: E402


class Device(Protocol):
    def screenshot(self) -> Image.Image: ...
    def click(self, u: float, v: float) -> None: ...
    def long_press(self, u: float, v: float, duration_s: float = 0.8) -> None: ...
    def swipe(self, u1: float, v1: float, u2: float, v2: float, duration_s: float = 0.8) -> None: ...
    def back(self) -> None: ...
    def home(self) -> None: ...
    def type_text(self, text: str) -> None: ...


DEEP_MERGE_JS = """
(patch) => {
  function merge(dst, src) {
    for (const [k, v] of Object.entries(src)) {
      if (v && typeof v === 'object' && !Array.isArray(v) && dst[k] && typeof dst[k] === 'object' && !Array.isArray(dst[k])) {
        merge(dst[k], v);
      } else {
        dst[k] = v;
      }
    }
  }
  merge(window.hmi.S, patch);
  window.hmi.render();
  return JSON.parse(window.hmi.state());
}
"""


class ChromiumBrowserDevice:
    """Drives the real car_hmi frontend in headless Chromium at 1280x800 via pointer/touch events."""

    def __init__(
        self,
        html_path: str | Path,
        *,
        image_condition: str = "clean",
        camera_seed: int = 0,
        settle_ms: int = 180,
    ) -> None:
        self.html_path = Path(html_path).resolve()
        self.image_condition = image_condition
        self.camera_seed = camera_seed
        self.settle_ms = settle_ms
        self._frame_seq = 0
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        self._page = self._browser.new_page(viewport={"width": FEED_W, "height": FEED_H}, device_scale_factor=1)
        self._page.route(
            "**/*",
            lambda r: r.continue_() if r.request.url.startswith(("file:", "data:", "blob:")) else r.abort(),
        )
        self._page.clock.set_fixed_time("2026-11-27T12:00:00Z")
        self._page.goto(self.html_path.as_uri())
        self._page.wait_for_function("window.hmi !== undefined")
        self._page.add_style_tag(content="*{transition:none!important;animation:none!important}")

    # ---- Pure visual Device protocol (exposed to Harness) ----
    def screenshot(self) -> Image.Image:
        raw = self._page.screenshot()
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if self.image_condition == "camera":
            bgr = camera_degrade_eval(bgr, seed=self.camera_seed + self._frame_seq)
        self._frame_seq += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def click(self, u: float, v: float) -> None:
        x = max(0.0, min(1.0, float(u))) * FEED_W
        y = max(0.0, min(1.0, float(v))) * FEED_H
        self._page.mouse.click(x, y)
        self._page.wait_for_timeout(self.settle_ms)

    def long_press(self, u: float, v: float, duration_s: float = 0.8) -> None:
        x = max(0.0, min(1.0, float(u))) * FEED_W
        y = max(0.0, min(1.0, float(v))) * FEED_H
        self._page.mouse.click(x, y, delay=int(duration_s * 1000))
        self._page.wait_for_timeout(self.settle_ms)

    def swipe(self, u1: float, v1: float, u2: float, v2: float, duration_s: float = 0.6) -> None:
        x1, y1 = max(0.0, min(1.0, float(u1))) * FEED_W, max(0.0, min(1.0, float(v1))) * FEED_H
        x2, y2 = max(0.0, min(1.0, float(u2))) * FEED_W, max(0.0, min(1.0, float(v2))) * FEED_H
        # Mouse pointer drag works seamlessly with car_hmi pointerdown/pointermove/pointerup sliders
        steps = 12
        self._page.mouse.move(x1, y1)
        self._page.mouse.down()
        for i in range(1, steps + 1):
            tx = x1 + (x2 - x1) * i / steps
            ty = y1 + (y2 - y1) * i / steps
            self._page.mouse.move(tx, ty)
            self._page.wait_for_timeout(max(10, int(duration_s * 1000 / steps)))
        self._page.mouse.up()
        self._page.wait_for_timeout(self.settle_ms)

    def back(self) -> None:
        self._page.evaluate("window.hmiBack()")
        self._page.wait_for_timeout(self.settle_ms)

    def home(self) -> None:
        self._page.evaluate("window.hmi.go('home'); window.hmi.render();")
        self._page.wait_for_timeout(self.settle_ms)

    def type_text(self, text: str) -> None:
        self._page.keyboard.insert_text(text)
        self._page.wait_for_timeout(self.settle_ms)

    # ---- Isolated Judge hooks (never exposed to Harness) ----
    def _judge_preset_state(self, patch: dict[str, Any]) -> dict[str, Any]:
        return self._page.evaluate(DEEP_MERGE_JS, patch)

    def _judge_snapshot_state(self) -> dict[str, Any]:
        return json.loads(self._page.evaluate("window.hmi.state()"))

    def _judge_eval_bool(self, js_expr: str) -> bool:
        return bool(self._page.evaluate(f"() => {{ const S = window.hmi.S; return Boolean({js_expr}); }}"))

    def close(self) -> None:
        try:
            self._browser.close()
        finally:
            self._pw.stop()


@dataclass
class PerturbationEvent:
    click_index: int
    subgoal_index: int
    kind: str
    uv: tuple[float, float] | None = None


class PerturbedDeviceWrapper:
    """Wraps a Device to inject deterministic physical perturbations invisible to the agent.

    Supported rules in `drop_clicks`:
      - {"on_global_click": 1}: swallow the N-th click globally (1-indexed).
      - {"on_subgoal_index": k, "attempt": 1}: swallow the N-th click issued during subgoal k.
    Also supports `drop_prob` (e.g. 0.15 for 15% physical missed-tap stress test) driven by a
    deterministic per-case RNG seed so paired A/B/C/D groups face identical drop schedules.
    """

    def __init__(
        self,
        inner: ChromiumBrowserDevice,
        drop_clicks: list[dict[str, Any]] | None = None,
        *,
        drop_prob: float = 0.0,
        drop_seed: int = 0,
    ) -> None:
        self._inner = inner
        self._rules = copy.deepcopy(drop_clicks or [])
        self._drop_prob = float(drop_prob)
        self._drop_rng = np.random.default_rng(drop_seed)
        self._global_clicks = 0
        self._subgoal_clicks: dict[int, int] = {}
        self._current_subgoal_idx = 0
        self.audit_events: list[PerturbationEvent] = []

    def set_subgoal_index_for_judge(self, idx: int) -> None:
        self._current_subgoal_idx = idx

    def _should_drop_click(self) -> bool:
        sg = self._current_subgoal_idx
        self._global_clicks += 1
        self._subgoal_clicks[sg] = self._subgoal_clicks.get(sg, 0) + 1
        for rule in self._rules:
            if rule.get("_consumed"):
                continue
            if "on_global_click" in rule and self._global_clicks == int(rule["on_global_click"]):
                rule["_consumed"] = True
                return True
            if "on_subgoal_index" in rule:
                if sg == int(rule["on_subgoal_index"]) and self._subgoal_clicks[sg] == int(rule.get("attempt", 1)):
                    rule["_consumed"] = True
                    return True
        if self._drop_prob > 0.0 and float(self._drop_rng.random()) < self._drop_prob:
            return True
        return False

    def screenshot(self) -> Image.Image:
        return self._inner.screenshot()

    def click(self, u: float, v: float) -> None:
        if self._should_drop_click():
            self.audit_events.append(
                PerturbationEvent(
                    click_index=self._global_clicks,
                    subgoal_index=self._current_subgoal_idx,
                    kind="dropped_click",
                    uv=(round(u, 4), round(v, 4)),
                )
            )
            # Simulate physical touch delay with zero UI effect
            self._inner._page.wait_for_timeout(self._inner.settle_ms)
            return
        self._inner.click(u, v)

    def long_press(self, u: float, v: float, duration_s: float = 0.8) -> None:
        self._inner.long_press(u, v, duration_s=duration_s)

    def swipe(self, u1: float, v1: float, u2: float, v2: float, duration_s: float = 0.6) -> None:
        self._inner.swipe(u1, v1, u2, v2, duration_s=duration_s)

    def back(self) -> None:
        self._inner.back()

    def home(self) -> None:
        self._inner.home()

    def type_text(self, text: str) -> None:
        self._inner.type_text(text)


class JudgeChannel:
    """Exclusive ground-truth evaluation handle isolated from the visual harness."""

    def __init__(self, browser_dev: ChromiumBrowserDevice, wrapper: PerturbedDeviceWrapper) -> None:
        self._browser = browser_dev
        self._wrapper = wrapper

    def preset_state(self, patch: dict[str, Any]) -> dict[str, Any]:
        return self._browser._judge_preset_state(patch)

    def snapshot_state(self) -> dict[str, Any]:
        return self._browser._judge_snapshot_state()

    def eval_bool(self, js_expr: str) -> bool:
        return self._browser._judge_eval_bool(js_expr)

    def perturbation_events(self) -> list[dict[str, Any]]:
        return [
            {"click_index": e.click_index, "subgoal_index": e.subgoal_index, "kind": e.kind, "uv": e.uv}
            for e in self._wrapper.audit_events
        ]
