"""Unified MAI-Gym-9B prompt construction and action/verifier parsing.

Shared across SFT data generation, short-task evaluation, and the long-task visual harness
to guarantee zero train/eval prompt drift.
"""
from __future__ import annotations

import json
import re
from typing import Any

# Standard MAI-Gym-9B / mobile_use XML tool schema (matches chat_template.jinja)
GROUNDING_SYSTEM_PROMPT = (
    "你是智能座舱车机视觉操控助手。输入为 1280x800 的车机屏幕截图和中文操作指令。\n"
    "请根据屏幕内容输出下一步物理触控动作，坐标使用 [0, 1000] 归一化整数坐标，左上角为 [0, 0]，右下角为 [1000, 1000]。\n"
    "可用动作：click(coordinate=[x, y])、swipe(coordinate=[x1, y1], coordinate2=[x2, y2])、"
    "back()、home()、terminate(status=\"success\"|\"failure\")。\n"
    "仅以如下格式输出动作调用，不要输出多余说明：\n"
    "<tool_call>\n"
    "<function=mobile_use>\n"
    "<parameter=action>\nclick\n</parameter>\n"
    "<parameter=coordinate>\n[x, y]\n</parameter>\n"
    "</function>\n"
    "</tool_call>"
)

VERIFIER_SYSTEM_PROMPT = (
    "你是智能座舱车机视觉状态核验器。输入为车机全屏截图或局部放大裁剪图，以及一个具体的状态核验问题。\n"
    "请严格只根据图像中可见的视觉证据回答，禁止猜测。如果图标或数字模糊、被遮挡或无法确认，status 必须输出 \"unknown\"。\n"
    "严格只输出一个 JSON 对象，格式为：\n"
    "{\"status\": \"achieved\"|\"not_achieved\"|\"unknown\", "
    "\"observed_page\": \"home|climate|music|phone|nav|apps|settings|app_detail|unknown\", "
    "\"observed_value\": \"简短状态值\", \"evidence\": \"视觉依据\"}"
)

_NUM = r"-?\d+(?:\.\d+)?"


def format_tool_call(action: str, **params: Any) -> str:
    """Render a native MAI-Gym-9B XML tool call string."""
    lines = ["<tool_call>", "<function=mobile_use>", f"<parameter=action>\n{action}\n</parameter>"]
    for k, v in params.items():
        if v is None:
            continue
        val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        lines.append(f"<parameter={k}>\n{val_str}\n</parameter>")
    lines.append("</function>")
    lines.append("</tool_call>")
    return "\n".join(lines)


def build_action_messages(
    image_url_or_placeholder: str | None,
    instruction: str,
    history_text: str = "",
    hint_text: str = "",
    *,
    for_openai_api: bool = True,
) -> list[dict[str, Any]]:
    """Build chat messages for single-step or multi-step action prediction."""
    parts = [f"指令：{instruction}"]
    if history_text:
        parts.append(f"已执行动作历史：\n{history_text}")
    if hint_text:
        parts.append(f"当前提示：{hint_text}")
    user_text = "\n".join(parts)

    if for_openai_api:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": image_url_or_placeholder}},
            {"type": "text", "text": user_text},
        ]
    else:
        # HuggingFace processor / SFT format
        content = [
            {"type": "image"},
            {"type": "text", "text": user_text},
        ]

    return [
        {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def build_verifier_messages(
    image_url_or_placeholder: str | None,
    question: str,
    *,
    for_openai_api: bool = True,
) -> list[dict[str, Any]]:
    """Build chat messages for visual state verification."""
    if for_openai_api:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": image_url_or_placeholder}},
            {"type": "text", "text": question},
        ]
    else:
        content = [
            {"type": "image"},
            {"type": "text", "text": question},
        ]
    return [
        {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    return text.strip()


def _parse_xy(raw: str) -> list[float] | None:
    nums = [float(x) for x in re.findall(_NUM, raw)]
    if len(nums) >= 4:
        return [(nums[0] + nums[2]) / 2.0, (nums[1] + nums[3]) / 2.0]
    if len(nums) >= 2:
        return [nums[0], nums[1]]
    return None


def parse_action(raw_text: str) -> dict[str, Any] | None:
    """Parse MAI-Gym XML tool_call, JSON tool_call, or raw point output into normalized action dict.

    Coordinates are returned in 0-1000 scale as [x, y] (or None if not applicable).
    """
    text = strip_thinking(raw_text)
    if not text:
        return None

    # 1. Native MAI-Gym XML format: <parameter=name>value</parameter>
    params = dict(re.findall(r"<parameter=([a-zA-Z0-9_]+)>\s*(.*?)\s*</parameter>", text, flags=re.S))
    if params:
        act = params.get("action", "").strip().lower()
        if not act:
            # Infer action if coordinate exists
            if "coordinate" in params or "point" in params:
                act = "click"
        res: dict[str, Any] = {"action": act}
        for k in ("coordinate", "coordinate2", "point", "start_point", "end_point"):
            if k in params:
                xy = _parse_xy(params[k])
                if xy is not None:
                    if k in ("point", "start_point"):
                        res["coordinate"] = xy
                    elif k == "end_point":
                        res["coordinate2"] = xy
                    else:
                        res[k] = xy
        if "status" in params:
            res["status"] = params["status"].strip().strip('"\'')
        if "text" in params:
            res["text"] = params["text"].strip()
        if "button" in params:
            res["button"] = params["button"].strip().lower()
        if act == "system_button" and res.get("button") in ("back", "home"):
            res["action"] = res["button"]
        return res

    # 2. JSON inside <tool_call>...</tool_call> or fenced json
    tc = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.S)
    candidate_json = tc.group(1) if tc else None
    if not candidate_json:
        jb = re.search(r"\{.*\"(?:action|coordinate|point_2d|point)\".*\}", text, flags=re.S)
        candidate_json = jb.group(0) if jb else None
    if candidate_json:
        try:
            obj = json.loads(candidate_json)
            if isinstance(obj, dict):
                args = obj.get("arguments", obj)
                if isinstance(args, dict):
                    act = str(args.get("action", "click")).lower()
                    res = {"action": act}
                    for k in ("coordinate", "coordinate2", "point_2d", "point"):
                        if k in args and args[k] is not None:
                            xy = _parse_xy(str(args[k]))
                            if xy is not None:
                                res["coordinate" if k != "coordinate2" else "coordinate2"] = xy
                    if "status" in args:
                        res["status"] = str(args["status"])
                    if "text" in args:
                        res["text"] = str(args["text"])
                    if act == "system_button":
                        btn = str(args.get("button", "")).lower()
                        if btn in ("back", "home"):
                            res["action"] = btn
                    return res
        except Exception:
            pass

    # 3. Fallback: terminate keyword or raw coordinate pair [x, y] / (x, y)
    if re.search(r"\bterminate\b|任务已完成|已完成", text, flags=re.I):
        st = "failure" if re.search(r"fail|失败|无法", text, flags=re.I) else "success"
        return {"action": "terminate", "status": st}

    m = re.search(rf"[\[(]\s*({_NUM})\s*,\s*({_NUM})(?:\s*,\s*({_NUM})\s*,\s*({_NUM}))?\s*[\])]", text)
    if m:
        vals = [float(x) for x in m.groups() if x is not None]
        xy = [(vals[0] + vals[2]) / 2.0, (vals[1] + vals[3]) / 2.0] if len(vals) == 4 else [vals[0], vals[1]]
        return {"action": "click", "coordinate": xy}

    return None


def parse_verifier_json(raw_text: str) -> dict[str, Any]:
    """Parse visual verifier JSON output safely, defaulting to status='unknown' on parse errors."""
    text = strip_thinking(raw_text)
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    body = fenced.group(1) if fenced else text
    m = re.search(r"\{.*\}", body, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                st = str(obj.get("status", "unknown")).strip().lower()
                if st not in ("achieved", "not_achieved", "unknown"):
                    st = "unknown"
                return {
                    "status": st,
                    "observed_page": str(obj.get("observed_page", "unknown")).strip(),
                    "observed_value": str(obj.get("observed_value", "")).strip(),
                    "evidence": str(obj.get("evidence", "")).strip(),
                }
        except Exception:
            pass
    return {
        "status": "unknown",
        "observed_page": "unknown",
        "observed_value": "",
        "evidence": f"parse_failed: {text[:160]}",
    }
