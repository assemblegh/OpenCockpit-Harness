"""Two-stage narrowed visual verifier for the car HMI visual harness.

Pure-vision contract:
- Consumes ONLY RGB screenshots (and optional cropped ROI zooms).
- Never accesses DOM, `window.hmi`, or simulator truth.
- Always returns tri-state status: "achieved" | "not_achieved" | "unknown".
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image

from mai_client import MaiVlmClient
from subgoals import SubgoalSpec

# Exact CSS-aligned ROI boxes (u1, v1, u2, v2) in normalized [0, 1] screen coordinates
ROI_LEFT_MEDIA = (0.02, 0.75, 0.33, 0.87)
ROI_MUSIC_MAIN = (0.50, 0.30, 0.96, 0.56)
ROI_SEAT_FL = (0.54, 0.11, 0.67, 0.42)
ROI_SEAT_FR = (0.68, 0.11, 0.81, 0.42)
ROI_CALL_HANGUP = (0.12, 0.69, 0.23, 0.84)
ROI_PHONE_PNUM = (0.48, 0.08, 0.97, 0.21)


@dataclass
class VerificationResult:
    status: str  # achieved | not_achieved | unknown
    observed_page: str
    observed_value: str
    evidence: str
    region_uv: tuple[float, float, float, float]
    latency_s: float
    raw_output: str = ""
    roi_image: Image.Image | None = None

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "observed_page": self.observed_page,
            "observed_value": self.observed_value,
            "evidence": self.evidence,
            "region_uv": [round(x, 4) for x in self.region_uv],
            "latency_s": self.latency_s,
        }


def frame_diff_l1(before: Image.Image, after: Image.Image) -> float:
    """Mean absolute pixel difference (0-255) excluding the top status bar (v < 0.06)."""
    a = np.asarray(before.convert("RGB"), dtype=np.float32)
    b = np.asarray(after.convert("RGB").resize(before.size), dtype=np.float32)
    h = a.shape[0]
    y0 = int(round(0.06 * h))
    return float(np.abs(a[y0:] - b[y0:]).mean())


def roi_diff_l1(before: Image.Image, after: Image.Image, uv_box: tuple[float, float, float, float]) -> float:
    """Mean absolute pixel difference (0-255) strictly inside a normalized ROI box."""
    a = np.asarray(before.convert("RGB"), dtype=np.float32)
    b = np.asarray(after.convert("RGB").resize(before.size), dtype=np.float32)
    h, w = a.shape[:2]
    x1 = max(0, int(round(uv_box[0] * w)))
    y1 = max(0, int(round(uv_box[1] * h)))
    x2 = min(w, int(round(uv_box[2] * w)))
    y2 = min(h, int(round(uv_box[3] * h)))
    if x2 <= x1 or y2 <= y1:
        return frame_diff_l1(before, after)
    return float(np.abs(a[y1:y2, x1:x2] - b[y1:y2, x1:x2]).mean())


def crop_zoom_pil(image: Image.Image, uv_box: tuple[float, float, float, float], zoom: float = 2.5) -> Image.Image:
    w, h = image.size
    x1 = max(0, int(round(uv_box[0] * w)))
    y1 = max(0, int(round(uv_box[1] * h)))
    x2 = min(w, int(round(uv_box[2] * w)))
    y2 = min(h, int(round(uv_box[3] * h)))
    crop = image.crop((x1, y1, x2, y2))
    if crop.size[0] < 4 or crop.size[1] < 4:
        return image
    arr = cv2.cvtColor(np.asarray(crop.convert("RGB")), cv2.COLOR_RGB2BGR)
    up = cv2.resize(arr, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(cv2.cvtColor(up, cv2.COLOR_BGR2RGB))


class VisualVerifier:
    def __init__(self, vlm: MaiVlmClient) -> None:
        self.vlm = vlm

    def _ask(
        self,
        image: Image.Image,
        question: str,
        region_uv: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        zoom: float = 1.0,
    ) -> VerificationResult:
        roi_img = None
        query_img = image
        if region_uv != (0.0, 0.0, 1.0, 1.0):
            roi_img = crop_zoom_pil(image, region_uv, zoom=zoom)
            query_img = roi_img
        parsed, raw, dt = self.vlm.verify_image(query_img, question)
        return VerificationResult(
            status=parsed["status"],
            observed_page=parsed["observed_page"],
            observed_value=parsed["observed_value"],
            evidence=parsed["evidence"],
            region_uv=region_uv,
            latency_s=dt,
            raw_output=raw,
            roi_image=roi_img,
        )

    def verify_subgoal(self, image: Image.Image, sg: SubgoalSpec) -> VerificationResult:
        k = sg.verifier_key
        a = sg.verifier_args

        # 1. Page-level navigation check
        if k == "page_check":
            target_page = a["target_page"]
            cn = {
                "home": "桌面首页（右侧为导航、天气、续航、胎压、场景卡片）",
                "climate": "空调全屏控制页（中央有六座俯视座椅图与空调风量温度区）",
                "apps": "应用中心网格页（标题为“应用中心”，包含多个方形彩色应用图标）",
                "settings": "车辆设置页（左侧为两列设置分类菜单）",
                "phone": "电话页面（标题为“电话”，含最近通话/通讯录/拨号键盘/蓝牙设置标签）",
                "nav": "导航全屏地图页（右侧整个面板均为全屏地图，不含桌面天气、续航、胎压、场景卡片）",
                "music": "音乐应用页（标题为“音乐”，含曲目列表与歌词）",
            }.get(target_page, target_page)
            return self._ask(
                image,
                f"核验目标：当前屏幕是否正处于{cn}？请准确填写 observed_page（如 home/climate/apps/settings/phone/nav/music/app_detail）。",
            )

        # 2. Weather app page check (strictly separates home weather card vs opened app!)
        if k == "weather_app":
            return self._ask(
                image,
                "核验目标：是否已打开独立的天气应用页面？（注意：桌面首页的天气信息卡片不算已打开应用）",
            )

        # 3. Music play / pause two-stage check (Stage 1 page -> Stage 2 local ROI zoom)
        if k == "music_play":
            want_play = bool(a.get("want_play", True))
            # Check if we're on climate full-screen page where media card is hidden
            stage1 = self._ask(
                image,
                "核验目标：当前屏幕左侧是否有音乐播放卡片，或者当前是否在音乐页面？（如果是空调全屏页，左下角没有音乐卡片则 status 为 not_achieved，observed_page 填 climate）",
            )
            if stage1.observed_page == "climate":
                return VerificationResult(
                    status="not_achieved",
                    observed_page="climate",
                    observed_value="media_hidden_on_climate",
                    evidence="当前在空调全屏页，无法直接观察音乐播放按钮",
                    region_uv=(0.0, 0.0, 1.0, 1.0),
                    latency_s=stage1.latency_s,
                    raw_output=stage1.raw_output,
                )
            roi = ROI_MUSIC_MAIN if stage1.observed_page == "music" else ROI_LEFT_MEDIA
            q = (
                "核验目标：音乐当前是否正在播放？（注意：播放/暂停键内部显示“两条竖线”表示正在播放，“三角形”表示已暂停）"
                if want_play
                else "核验目标：音乐当前是否已暂停？（注意：播放/暂停键内部显示“三角形”表示已暂停，“两条竖线”表示正在播放）"
            )
            stage2 = self._ask(image, q, region_uv=roi, zoom=2.5)
            stage2.latency_s = round(stage1.latency_s + stage2.latency_s, 3)
            if stage2.observed_page == "unknown" and stage1.observed_page != "unknown":
                stage2.observed_page = stage1.observed_page
            return stage2

        # 4. Seat heating two-stage check (Stage 1 climate page -> Stage 2 exact fl/fr ROI zoom!)
        if k == "seat_heat":
            seat = a["seat"]
            seat_cn = a["seat_cn"]
            level = int(a["level"])
            stage1 = self._ask(
                image,
                "核验目标：当前屏幕是否已进入空调全屏控制页（可看到六座座椅俯视图）？",
            )
            if stage1.status != "achieved" and stage1.observed_page != "climate":
                return VerificationResult(
                    status="not_achieved",
                    observed_page=stage1.observed_page,
                    observed_value="not_on_climate_page",
                    evidence=f"当前在 {stage1.observed_page} 页，尚未进入空调页，无法确认{seat_cn}座椅加热",
                    region_uv=(0.0, 0.0, 1.0, 1.0),
                    latency_s=stage1.latency_s,
                    raw_output=stage1.raw_output,
                )
            roi = ROI_SEAT_FR if seat == "fr" else ROI_SEAT_FL
            stage2 = self._ask(
                image,
                f"核验目标：空调页{seat_cn}座椅加热是否已调到 {level} 档？（注意区分橙红色加热按钮与蓝色通风按钮的角标数字）",
                region_uv=roi,
                zoom=2.5,
            )
            stage2.latency_s = round(stage1.latency_s + stage2.latency_s, 3)
            stage2.observed_page = "climate"
            return stage2

        # 5. Climate power switch
        if k == "climate_power":
            want_on = bool(a.get("want_on", True))
            q = "核验目标：前排空调总开关是否已开启？" if want_on else "核验目标：前排空调总开关是否已关闭？"
            return self._ask(image, q)

        # 6. Climate temperature
        if k == "climate_temp":
            side_cn = a["side_cn"]
            target = float(a["target"])
            res = self._ask(image, f"核验目标：{side_cn}温度当前是否为 {target:.1f} 度？")
            m = re.search(r"(\d{2}(?:\.\d)?)", res.evidence or res.observed_value or "")
            if m:
                try:
                    obs_t = float(m.group(1))
                    res.observed_value = f"{obs_t:.1f}"
                    res.status = "achieved" if abs(obs_t - target) < 0.05 else "not_achieved"
                except ValueError:
                    pass
            return res

        # 7. Steering wheel heating
        if k == "wheel_heat":
            want_on = bool(a.get("want_on", True))
            state_txt = "高亮开启" if want_on else "未高亮关闭"
            return self._ask(image, f"核验目标：方向盘加热图标当前是否处于{state_txt}状态？")

        # 8. Phone keypad / digits / calling
        if k == "phone_keypad_ready":
            return self._ask(image, "核验目标：当前电话页面是否已切换到拨号键盘界面（可见 0-9 数字按键和绿色拨打键）？")
        if k == "phone_digits":
            pref = a["expected_prefix"]
            return self._ask(image, f"核验目标：拨号键盘顶部号码栏是否已完整输入 {pref}？")
        if k == "phone_calling":
            # Pure-vision red circular hangup button detector in left call-card ROI
            arr = np.asarray(image.convert("RGB"), dtype=np.float32)
            h, w = arr.shape[:2]
            x1 = max(0, int(round(ROI_CALL_HANGUP[0] * w)))
            y1 = max(0, int(round(ROI_CALL_HANGUP[1] * h)))
            x2 = min(w, int(round(ROI_CALL_HANGUP[2] * w)))
            y2 = min(h, int(round(ROI_CALL_HANGUP[3] * h)))
            patch = arr[y1:y2, x1:x2]
            r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
            red_mask = (r > 155.0) & ((r - g) > 55.0) & ((r - b) > 55.0)
            red_frac = float(red_mask.mean()) if patch.size else 0.0
            roi_img = crop_zoom_pil(image, ROI_CALL_HANGUP, zoom=2.0)
            if red_frac >= 0.16:
                return VerificationResult(
                    status="achieved",
                    observed_page="phone",
                    observed_value="calling",
                    evidence=f"左侧面板已弹出通话界面（视觉检测到红色挂断按钮，红像素占比 {red_frac:.2f}）",
                    region_uv=ROI_CALL_HANGUP,
                    latency_s=0.01,
                    roi_image=roi_img,
                )
            return VerificationResult(
                status="not_achieved",
                observed_page="phone",
                observed_value="not_calling",
                evidence=f"左侧面板未检测到红色挂断按钮（红像素占比 {red_frac:.2f}），尚未发起通话",
                region_uv=ROI_CALL_HANGUP,
                latency_s=0.01,
                roi_image=roi_img,
            )

        # 9. Settings text visible / toggle / brightness
        if k == "text_visible":
            txt = a["expected_text"]
            return self._ask(image, f"核验目标：当前设置页面右侧内容区是否已显示“{txt}”设置项？")
        if k == "settings_toggle":
            label = a["label"]
            want_txt = "开启" if a.get("want_on", True) else "关闭"
            return self._ask(image, f"核验目标：设置页中“{label}”一栏当前选中高亮的选项是否为“{want_txt}”？")
        if k == "bright_auto":
            want_txt = "开启高亮" if a.get("want_auto", False) else "关闭未高亮"
            return self._ask(image, f"核验目标：屏幕亮度一栏右侧的“自动”按钮是否处于{want_txt}状态？")
        if k == "bright_value":
            t = int(a["target"])
            tol = int(a.get("tol", 6))
            res = self._ask(
                image,
                f"核验目标：自动亮度是否已关闭，且屏幕亮度在 {t - tol} 到 {t + tol} 之间？",
            )
            ev = res.evidence or ""
            m = re.search(r"亮度(?:滑块|滑条)?为\s*(\d{1,3})", ev) or re.search(r"(\d{1,3})", res.observed_value or "")
            auto_off = bool(re.search(r"自动按钮(?:未选中|已关闭|未高亮|未开启)|自动亮度(?:已关闭|未开启)", ev))
            if m:
                try:
                    obs_b = int(m.group(1))
                    res.observed_value = str(obs_b)
                    if auto_off:
                        res.status = "achieved" if abs(obs_b - t) <= tol else "not_achieved"
                except ValueError:
                    pass
            return res

        # 10. Nav stages & route option
        if k == "nav_stage":
            st = a["stage"]
            desc = "路线规划卡片（可见推荐/最快/少收费及开始导航按钮）" if st == "route" else "正在导航界面（顶部显示转向指引，底部显示退出导航按钮）"
            return self._ask(image, f"核验目标：当前导航页是否已进入{desc}？")
        if k == "nav_opt":
            opt = a["opt_label"]
            return self._ask(image, f"核验目标：路线规划卡片中“{opt}”选项是否已选中高亮？")

        # 11. Generic fallback
        return self._ask(image, f"核验目标：是否已完成“{sg.clause}”？")
