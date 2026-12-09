"""Unified OpenAI-compatible client for MAI-Gym-9B policy actions and visual verification."""
from __future__ import annotations

import base64
import io
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carbench"))
from mai_protocol import (  # noqa: E402
    build_action_messages,
    build_verifier_messages,
    parse_action,
    parse_verifier_json,
)


@dataclass
class NormalizedAction:
    kind: str  # click | swipe | back | home | terminate | invalid
    uv: tuple[float, float] | None = None
    uv2: tuple[float, float] | None = None
    status: str = ""
    text: str = ""
    raw_output: str = ""
    latency_s: float = 0.0
    parse_attempts: int = 1


def _img_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/png;base64," + b64


def _norm_xy(xy: list[float] | None) -> tuple[float, float] | None:
    if not xy or len(xy) < 2:
        return None
    x, y = float(xy[0]), float(xy[1])
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        return (x, y)
    return (max(0.0, min(1.0, x / 1000.0)), max(0.0, min(1.0, y / 1000.0)))


class MaiVlmClient:
    def __init__(
        self,
        base_url: str,
        model_name: str = "mai-gym-9b",
        *,
        timeout_s: float = 120.0,
        enable_thinking: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_s = timeout_s
        self.enable_thinking = enable_thinking

    def _chat(self, messages: list[dict[str, Any]], max_tokens: int = 192) -> tuple[str, float]:
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        t0 = time.monotonic()
        with requests.Session() as sess:
            sess.trust_env = False
            rep = sess.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout_s)
        rep.raise_for_status()
        msg = rep.json()["choices"][0]["message"]
        text = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
        return text, round(time.monotonic() - t0, 3)

    def predict_action(
        self,
        image: Image.Image,
        instruction: str,
        history_text: str = "",
        hint_text: str = "",
        max_retries: int = 2,
    ) -> NormalizedAction:
        img_url = _img_to_data_url(image)
        raw_out = ""
        total_s = 0.0
        for attempt in range(1, max_retries + 1):
            extra = hint_text
            if attempt > 1:
                extra = (extra + "\n" if extra else "") + "请严格使用 <tool_call><function=mobile_use>...</function></tool_call> 输出坐标。"
            msgs = build_action_messages(img_url, instruction, history_text=history_text, hint_text=extra, for_openai_api=True)
            try:
                raw_out, dt = self._chat(msgs, max_tokens=512 if self.enable_thinking else 192)
                total_s += dt
                parsed = parse_action(raw_out)
                if parsed:
                    act = parsed.get("action", "")
                    if act in ("click", "long_press") and parsed.get("coordinate"):
                        return NormalizedAction(
                            kind=act,
                            uv=_norm_xy(parsed["coordinate"]),
                            raw_output=raw_out,
                            latency_s=round(total_s, 3),
                            parse_attempts=attempt,
                        )
                    if act in ("swipe", "scroll") and parsed.get("coordinate") and parsed.get("coordinate2"):
                        return NormalizedAction(
                            kind="swipe",
                            uv=_norm_xy(parsed["coordinate"]),
                            uv2=_norm_xy(parsed["coordinate2"]),
                            raw_output=raw_out,
                            latency_s=round(total_s, 3),
                            parse_attempts=attempt,
                        )
                    if act in ("back", "home"):
                        return NormalizedAction(kind=act, raw_output=raw_out, latency_s=round(total_s, 3), parse_attempts=attempt)
                    if act == "terminate":
                        return NormalizedAction(
                            kind="terminate",
                            status=parsed.get("status", "success"),
                            raw_output=raw_out,
                            latency_s=round(total_s, 3),
                            parse_attempts=attempt,
                        )
            except Exception as exc:
                raw_out = f"ERROR: {exc}"
                time.sleep(0.5)
        return NormalizedAction(kind="invalid", raw_output=raw_out, latency_s=round(total_s, 3), parse_attempts=max_retries)

    def verify_image(self, image: Image.Image, question: str) -> tuple[dict[str, Any], str, float]:
        img_url = _img_to_data_url(image)
        msgs = build_verifier_messages(img_url, question, for_openai_api=True)
        try:
            raw_out, dt = self._chat(msgs, max_tokens=384 if self.enable_thinking else 192)
            parsed = parse_verifier_json(raw_out)
            return parsed, raw_out, dt
        except Exception as exc:
            return (
                {"status": "unknown", "observed_page": "unknown", "observed_value": "", "evidence": f"error: {exc}"},
                f"ERROR: {exc}",
                0.0,
            )

    def plan_subgoals(self, image: Image.Image, instruction: str) -> tuple[str, float]:
        """Dynamic VLM task planner: decompose any open-ended / colloquial GUI instruction into JSON milestones."""
        img_url = _img_to_data_url(image)
        sys_prompt = (
            "你是一个通用的纯视觉 GUI 长程任务规划器。根据当前屏幕截图和用户自然语言指令，"
            "将任务拆解为有序、可视觉核验的原子操作步骤，仅输出 JSON 数组（不要输出多余解释）。\n"
            "每个元素必须包含字段：\n"
            '  "clause": 简短中文步骤名,\n'
            '  "goal_type": "open_page_or_app" | "toggle_state" | "cyclic_level" | "stepper_or_slider" | "sequential_input",\n'
            '  "action_prompt": 面向视觉定位模型的清晰中文点击指令（如“点击‘车辆设置’按钮”、“点击‘外观’一栏的‘深色’”）, \n'
            '  "expected_page": 目标页面名或 null,\n'
            '  "target_entity": 操作目标名称,\n'
            '  "desired_value": 期望目标状态或数值,\n'
            '  "verifier_key": "page_check" | "efr_nav_tab" | "efr_option_seg" | "efr_toggle_seg" | "efr_toggle_btn" | "efr_action_change" | "music_play" | "climate_temp" | "seat_heat" | "bright_value",\n'
            '  "verifier_args": 核验参数字典（如 {"target_page": "settings"} 或 {"expect_region": "any"}）。'
        )
        msgs = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": f"用户指令：{instruction}\n请输出 JSON 步骤数组："},
                ],
            },
        ]
        try:
            return self._chat(msgs, max_tokens=768)
        except Exception as exc:
            return f"ERROR: {exc}", 0.0
