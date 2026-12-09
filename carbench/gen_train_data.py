"""Synthesize large-scale joint SFT training data directly from car_hmi source code.

Generates:
1. Single-step grounding samples across randomized car HMI states (clean + camera-degraded),
   strictly excluding the 4 held-out evaluation pages.
2. Visual state verification samples (full screen & local ROI crops) directly supervised from
   window.hmi.S ground truth so the fine-tuned MAI-Gym-9B excels at BOTH clicking and
   self-verification inside the visual harness.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

from common import (
    FEED,
    STAGE_H,
    STAGE_W,
    camera_augment_train,
    describe,
    is_icon_only,
    where,
)
from gen_eval_screens import VISIBLE_CONTROLS_JS
from mai_protocol import (
    GROUNDING_SYSTEM_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
    format_tool_call,
)

# All non-held-out settings (cat, sub) pairs (STRICTLY excludes secure/sentry and assistant/timbre)
TRAIN_SETTINGS_SUBS: list[tuple[str, str]] = [
    ("vehicle", "quick"),
    ("vehicle", "light"),
    ("vehicle", "door"),
    ("vehicle", "drive"),
    ("vehicle", "mirr"),
    ("vehicle", "seats"),
    ("vehicle", "charge"),
    ("vehicle", "tail"),
    ("vehicle", "maint"),
    ("adas", "assist"),
    ("adas", "safety"),
    ("adas", "parking"),
    ("navset", "pref"),
    ("navset", "voice"),
    ("navset", "mapset"),
    ("display", "screen"),
    ("display", "hud"),
    ("display", "wallp"),
    ("sound", "volume"),
    ("sound", "effect"),
    ("sound", "tone"),
    ("conn", "bt"),
    ("conn", "wlan"),
    ("conn", "hotspot"),
    ("assistant", "wake"),
    ("secure", "kids"),
    ("system", "general"),
    ("system", "ota"),
    ("system", "about"),
]

# Non-held-out page pool with sampling weights (oversampling climate & icon-rich pages)
PAGE_POOL: list[tuple[str, float]] = [
    ("climate", 0.24),
    ("home", 0.14),
    ("apps", 0.10),
    ("music", 0.10),
    ("phone_keypad", 0.08),
    ("phone_contacts", 0.04),
    ("phone_bt", 0.03),
    ("nav_idle", 0.05),
    ("nav_search", 0.04),
    ("nav_guide", 0.04),
    ("stub", 0.04),
    ("settings", 0.10),
]

STUB_APPS = [
    ["video", "视频", "video", "#8a5cf6"],
    ["camera", "相机", "camera", "#ff8a1f"],
    ["weather", "天气", "cloud", "#3aa0ff"],
    ["calendar", "日历", "cal", "#f04a4a"],
    ["charge", "充电地图", "bolt", "#12b886"],
    ["manual", "用户手册", "book", "#5d6cf0"],
    ["tasks", "任务大师", "list", "#e0a100"],
    ["game", "游戏", "game", "#e64980"],
    ["browser", "浏览器", "globe", "#2aa9a0"],
    ["album", "相册", "image", "#f76707"],
    ["energy", "能耗", "gauge", "#40a02b"],
    ["dvr", "行车记录", "video", "#495057"],
]

TOASTS = [
    "尾门已打开", "后视镜已折叠", "车辆已上锁", "方向盘加热已开启",
    "小憩模式已开启", "已回到当前位置", "开始导航，前往公司",
]

# Precise natural-language aliases for hard controls (improves both short-task & long-task generalization)
HARD_ALIASES: dict[str, list[str]] = {
    "media.play": ["播放暂停按钮", "左下角音乐卡片的播放或暂停按钮", "继续播放音乐按钮", "暂停音乐按钮"],
    "music.play": ["播放暂停按钮", "音乐页面的播放或暂停按钮"],
    "dock.apps": ["应用中心按钮", "底栏的应用中心图标", "打开应用中心"],
    "dock.climate": ["空调按钮", "底栏的空调风扇图标", "打开空调"],
    "dock.settings": ["车辆设置按钮", "底栏的车辆设置图标", "打开车辆设置"],
    "dock.home": ["桌面按钮", "底栏的首页图标", "回到桌面"],
    "dock.phone": ["电话按钮", "底栏的电话图标", "打开电话"],
    "dock.nav": ["导航按钮", "底栏的导航图标", "打开导航"],
    "dock.music": ["音乐按钮", "底栏的音乐图标", "打开音乐"],
    "dock.seatheat": ["主驾座椅加热按钮", "底栏的主驾座椅加热图标"],
    "clim.seat.fl.heat": ["主驾座椅加热按钮", "空调页主驾座椅的加热图标"],
    "clim.seat.fr.heat": ["副驾座椅加热按钮", "空调页副驾座椅的加热图标", "右侧副驾区域的座椅加热"],
    "clim.seat.fl.vent": ["主驾座椅通风按钮", "空调页主驾座椅的通风图标"],
    "clim.seat.fr.vent": ["副驾座椅通风按钮", "空调页副驾座椅的通风图标"],
    "clim.seat.fl.massage": ["主驾座椅按摩按钮", "空调页主驾座椅的按摩图标"],
    "clim.seat.fr.massage": ["副驾座椅按摩按钮", "空调页副驾座椅的按摩图标"],
    "clim.power": ["前排空调开关按钮", "打开或关闭前排空调"],
    "clim.wheel": ["方向盘加热按钮", "空调页座椅图顶部的方向盘加热图标"],
    "apps.weather": ["“天气”应用图标", "应用中心里的天气图标"],
}


def random_state_js(rng: random.Random) -> tuple[str, dict[str, Any]]:
    """Build a randomized non-held-out car HMI state JS snippet + summary dict."""
    pages, weights = zip(*PAGE_POOL)
    kind = rng.choices(pages, weights=weights, k=1)[0]

    theme = rng.choice([0, 1])
    wall = rng.choice([0, 1, 2])
    font = rng.choices([0, 1], weights=[0.8, 0.2])[0]
    bright = rng.randint(55, 100)
    bright_auto = rng.choice([True, False])
    play = rng.choice([True, False])
    track_i = rng.randint(0, 4)
    pos = rng.randint(0, 180)
    c_on = rng.choices([True, False], weights=[0.75, 0.25])[0]
    c_auto = rng.choice([True, False])
    c_ac = rng.choice([True, False])
    tL = rng.choice([x * 0.5 for x in range(32, 65)])
    tR = tL if rng.random() < 0.5 else rng.choice([x * 0.5 for x in range(32, 65)])
    fan = rng.randint(1, 7)
    mode = rng.choice([0, 1, 2])
    wheel = rng.choice([True, False])
    trunk = rng.choice([True, False])
    mirror = rng.choice([True, False])
    lock = rng.choice([True, False])
    nap = rng.choice([True, False])

    # Seat matrix: ensure rich coverage of tricky heat=0/vent=2 and heat=1,2,3 cases!
    def rand_seat(has_massage: bool = False, is_third: bool = False) -> list[int]:
        heat = rng.choices([0, 1, 2, 3], weights=[0.35, 0.2, 0.25, 0.2])[0]
        vent = rng.choices([0, 1, 2, 3], weights=[0.35, 0.15, 0.3, 0.2])[0]
        if is_third:
            return [heat, 0, rng.choice([0, 1])]
        return [heat, vent, rng.randint(0, 3) if has_massage else 0]

    seats = {
        "fl": rand_seat(has_massage=True),
        "fr": rand_seat(has_massage=True),
        "ml": rand_seat(),
        "mr": rand_seat(),
        "rl": rand_seat(is_third=True),
        "rr": rand_seat(is_third=True),
    }

    lines = [
        f"S.v.theme={theme};",
        f"S.v.wall={wall};",
        f"S.v.font={font};",
        f"S.v.bright={bright};",
        f"S.v.bright_auto={'true' if bright_auto else 'false'};",
        f"S.v.wheel={'true' if wheel else 'false'};",
        f"S.v.trunk={'true' if trunk else 'false'};",
        f"S.v.mirror={'true' if mirror else 'false'};",
        f"S.v.lock={'true' if lock else 'false'};",
        f"S.v.nap={'true' if nap else 'false'};",
        f"S.m.play={'true' if play else 'false'};",
        f"S.m.i={track_i};",
        f"S.m.pos={pos};",
        f"S.m.tab={rng.randint(0, 3)};",
        f"S.m.mode={rng.randint(0, 2)};",
        f"S.m.lyr={'true' if rng.random() < 0.7 else 'false'};",
        f"S.c.on={'true' if c_on else 'false'};",
        f"S.c.auto={'true' if c_auto else 'false'};",
        f"S.c.ac={'true' if c_ac else 'false'};",
        f"S.c.tL={tL}; S.c.tR={tR}; S.c.fan={fan}; S.c.mode={mode};",
        f"S.c.fdef={'true' if rng.random() < 0.3 else 'false'};",
        f"S.c.rec={'true' if rng.random() < 0.4 else 'false'};",
        f"S.c.ron={'true' if rng.random() < 0.5 else 'false'};",
        f"S.c.rt={rng.choice([20, 22, 24, 26])}; S.c.rfan={rng.randint(1, 7)}; S.c.rmode={rng.choice([0, 1])};",
        f"S.c.seat={json.dumps(seats)};",
    ]
    if rng.random() < 0.12:
        lines.append(f"S.toast={json.dumps(rng.choice(TOASTS), ensure_ascii=False)};")

    meta: dict[str, Any] = {
        "kind": kind,
        "theme": theme,
        "play": play,
        "c_on": c_on,
        "tL": tL,
        "tR": tR,
        "wheel": wheel,
        "bright": bright,
        "bright_auto": bright_auto,
        "seats": seats,
        "stub_app": None,
        "phone_num": "",
        "nav_st": "idle",
        "nav_dest": None,
        "set_cat": "vehicle",
        "set_sub": "quick",
    }

    if kind == "climate":
        lines.append("S.page='climate';")
    elif kind == "home":
        lines.append("S.page='home';")
    elif kind == "apps":
        lines.append("S.page='apps';")
    elif kind == "music":
        lines.append("S.page='music';")
    elif kind == "phone_keypad":
        num = "".join(rng.choices("0123456789", k=rng.choice([0, 3, 6, 10, 11])))
        lines.append(f"S.page='phone'; S.phone.tab='keypad'; S.phone.num={json.dumps(num)};")
        meta["phone_num"] = num
    elif kind == "phone_contacts":
        lines.append("S.page='phone'; S.phone.tab='contacts';")
    elif kind == "phone_bt":
        lines.append("S.page='phone'; S.phone.tab='bt';")
    elif kind == "nav_idle":
        lines.append("S.page='nav'; S.nav.st='idle';")
        meta["nav_st"] = "idle"
    elif kind == "nav_search":
        lines.append("S.page='nav'; S.nav.st='search';")
        meta["nav_st"] = "search"
    elif kind == "nav_guide":
        dest = rng.randint(0, 7)
        lines.append(f"S.page='nav'; S.nav.dest={dest}; S.nav.st='guide';")
        meta["nav_st"] = "guide"
        meta["nav_dest"] = dest
    elif kind == "stub":
        app = rng.choice(STUB_APPS)
        lines.append(f"S.stub={json.dumps(app, ensure_ascii=False)}; S.page='stub';")
        meta["stub_app"] = app
    elif kind == "settings":
        cat, sub = rng.choice(TRAIN_SETTINGS_SUBS)
        lines.append(f"S.page='settings'; S.set.cat='{cat}'; S.set.sub['{cat}']='{sub}';")
        meta["set_cat"] = cat
        meta["set_sub"] = sub
        # Randomize a few common setting values
        lines.append(f"S.v.amb_color={rng.randint(0, 7)}; S.v.headlamp={rng.randint(0, 3)};")
        lines.append(f"S.v.drive_mode={rng.randint(0, 2)}; S.v.eq={rng.randint(0, 3)};")

    return " ".join(lines), meta


def control_weight(cid: str, n: str) -> float:
    if cid.startswith(("clim.seat.", "clim.mode.", "clim.rmode.", "clim.wheel", "set.amb_color.")):
        return 4.5
    if cid.startswith(("dock.", "quick.", "media.")):
        return 0.45
    if is_icon_only(cid, n):
        return 3.0
    return 1.5


def make_grounding_record(img_rel: str, instr: str, x1000: int, y1000: int, tag: str) -> dict[str, Any]:
    ans = format_tool_call("click", coordinate=[x1000, y1000])
    return {
        "task_type": "grounding",
        "tag": tag,
        "image": img_rel,
        "messages": [
            {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"指令：{instr}"}]},
            {"role": "assistant", "content": ans},
        ],
    }


def make_verifier_record(img_rel: str, question: str, answer_obj: dict[str, str], tag: str) -> dict[str, Any]:
    return {
        "task_type": "verifier",
        "tag": tag,
        "image": img_rel,
        "messages": [
            {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
            {"role": "assistant", "content": json.dumps(answer_obj, ensure_ascii=False)},
        ],
    }


def crop_zoom(img_bgr: np.ndarray, uv_box: tuple[float, float, float, float], zoom: float = 3.0) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x1 = max(0, int(round(uv_box[0] * w)))
    y1 = max(0, int(round(uv_box[1] * h)))
    x2 = min(w, int(round(uv_box[2] * w)))
    y2 = min(h, int(round(uv_box[3] * h)))
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return img_bgr
    return cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)


def worker_render(
    worker_id: int,
    screen_ids: list[int],
    html_uri: str,
    out_dir: Path,
    samples_per_screen: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed + worker_id * 10007)
    np_rng = np.random.default_rng(seed + worker_id * 10007)
    img_dir = out_dir / "images"
    roi_dir = out_dir / "rois"
    records: list[dict[str, Any]] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        page = browser.new_page(viewport={"width": STAGE_W, "height": STAGE_H}, device_scale_factor=1)
        page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(("file:", "data:", "blob:")) else r.abort())
        page.clock.set_fixed_time("2026-11-27T12:00:00Z")
        page.goto(html_uri)
        page.wait_for_function("window.hmi !== undefined")
        page.add_style_tag(content="*{transition:none!important;animation:none!important}")

        for sid in screen_ids:
            # Reset state cleanly by reloading page every 25 screens (or resetting core fields)
            if sid % 25 == 0:
                page.goto(html_uri)
                page.wait_for_function("window.hmi !== undefined")
                page.add_style_tag(content="*{transition:none!important;animation:none!important}")

            js_setup, meta = random_state_js(rng)
            page.evaluate(f"() => {{ const S = window.hmi.S; S.toast = null; S.phone.call = null; S.stub = null; {js_setup} window.hmi.render(); }}")
            raw_png = page.screenshot()
            info = page.evaluate(VISIBLE_CONTROLS_JS)
            hid = set(info["hidden"])
            visible_ctrls = []
            for row in info["controls"]:
                cid, n, x, y, w, h = row
                if cid in hid:
                    continue
                d = describe(cid, n)
                if not d:
                    continue
                visible_ctrls.append((cid, n, d, x, y, w, h))

            if not visible_ctrls:
                continue

            arr = np.frombuffer(raw_png, dtype=np.uint8)
            img_stage = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            use_camera = (sid % 2 == 1)
            img_feed = camera_augment_train(img_stage, np_rng) if use_camera else cv2.resize(img_stage, FEED, interpolation=cv2.INTER_AREA)

            img_name = f"s{sid:05d}_{'k' if use_camera else 'c'}.jpg"
            cv2.imwrite(str(img_dir / img_name), img_feed, [cv2.IMWRITE_JPEG_QUALITY, 92])
            img_rel = f"images/{img_name}"

            # 1. Sample grounding targets from this screen
            weights = [control_weight(c[0], c[1]) for c in visible_ctrls]
            k_pick = min(samples_per_screen, len(visible_ctrls))
            chosen_indices = []
            # Sample without replacement weighted
            pool = list(range(len(visible_ctrls)))
            w_pool = list(weights)
            for _ in range(k_pick):
                idx = rng.choices(pool, weights=w_pool, k=1)[0]
                pos_in_pool = pool.index(idx)
                chosen_indices.append(idx)
                pool.pop(pos_in_pool)
                w_pool.pop(pos_in_pool)

            for idx in chosen_indices:
                cid, n, desc, x, y, w, h = visible_ctrls[idx]
                cx = x + w / 2.0
                cy = y + h / 2.0
                x1000 = max(0, min(1000, int(round(cx / STAGE_W * 1000.0))))
                y1000 = max(0, min(1000, int(round(cy / STAGE_H * 1000.0))))

                # Pick instruction variant: 65% canonical carbench phrasing, 20% spatial, 15% alias
                r = rng.random()
                if cid in HARD_ALIASES and r < 0.25:
                    instr = f"点击{rng.choice(HARD_ALIASES[cid])}"
                elif r < 0.40:
                    instr = f"点击{where([x, y, w, h])}的{desc}"
                else:
                    instr = f"点击{desc}"

                records.append(make_grounding_record(img_rel, instr, x1000, y1000, f"{meta['kind']}:{cid}"))

                # Slider percentage grounding (e.g., brightness slider to 40%)
                if cid == "set.bright" and w > 100:
                    pct = rng.choice([25, 35, 40, 45, 50, 60, 75, 80])
                    sx = x + w * (pct / 100.0)
                    sx1000 = max(0, min(1000, int(round(sx / STAGE_W * 1000.0))))
                    records.append(make_grounding_record(
                        img_rel,
                        f"点击“亮度”滑条上约 {pct}% 对应的位置，将屏幕亮度调到 {pct} 左右",
                        sx1000,
                        y1000,
                        f"slider_bright:{pct}",
                    ))

            # 2. Generate joint visual state verification samples from ground truth S!
            # (a0) General page classification check (teaches exact observed_page across all pages)
            if rng.random() < 0.35:
                true_page = "app_detail" if meta["kind"] == "stub" else meta["kind"].split("_")[0]
                ask_page = rng.choice([true_page, rng.choice(["home", "climate", "apps", "settings", "phone", "nav", "music"])])
                page_cn = {
                    "home": "桌面首页（右侧为导航、天气、续航、胎压、场景卡片）",
                    "climate": "空调全屏控制页（中央有六座俯视座椅图与空调风量温度区）",
                    "apps": "应用中心网格页（标题为“应用中心”，包含多个方形彩色应用图标）",
                    "settings": "车辆设置页（左侧为两列设置分类菜单）",
                    "phone": "电话页面（标题为“电话”，含最近通话/通讯录/拨号键盘/蓝牙设置标签）",
                    "nav": "导航全屏地图页（包含地图路线或搜索目的地）",
                    "music": "音乐应用页（标题为“音乐”，含曲目列表与歌词）",
                    "app_detail": "独立应用演示页",
                }[ask_page]
                records.append(make_verifier_record(
                    img_rel,
                    f"核验目标：当前屏幕是否正处于{page_cn}？请准确填写 observed_page（如 home/climate/apps/settings/phone/nav/music/app_detail）。",
                    {
                        "status": "achieved" if true_page == ask_page else "not_achieved",
                        "observed_page": true_page,
                        "observed_value": true_page,
                        "evidence": f"当前屏幕布局属于 {true_page} 页面",
                    },
                    "verify_page_check",
                ))

            # (a) Full-frame weather / page verification (critical for F02 fake-card failure!)
            if meta["kind"] in ("home", "apps", "stub") and rng.random() < 0.7:
                is_weather_app = (meta["kind"] == "stub" and meta["stub_app"] and meta["stub_app"][0] == "weather")
                page_label = "app_detail" if meta["kind"] == "stub" else meta["kind"]
                if is_weather_app:
                    ev = "屏幕为独立天气应用页面，顶部有返回按钮，中央显示天气图标和标题"
                    val = "weather_app_open"
                elif meta["kind"] == "home":
                    ev = "当前仍在桌面首页，右上角仅为天气展示卡片，并未进入独立天气应用"
                    val = "home_weather_card_only"
                elif meta["kind"] == "apps":
                    ev = "当前在应用中心网格页，尚未打开天气应用"
                    val = "apps_grid"
                else:
                    ev = f"当前打开的是{meta['stub_app'][1]}应用演示页，并非天气应用"
                    val = f"other_app_{meta['stub_app'][0]}"
                records.append(make_verifier_record(
                    img_rel,
                    "核验目标：是否已打开独立的天气应用页面？（注意：桌面首页的天气信息卡片不算已打开应用）",
                    {
                        "status": "achieved" if is_weather_app else "not_achieved",
                        "observed_page": page_label,
                        "observed_value": val,
                        "evidence": ev,
                    },
                    "verify_weather_page",
                ))

            # (b) Music play/pause ROI verification (critical for F01/F04/F07/F11!)
            if meta["kind"] != "climate" and rng.random() < 0.65:
                roi_box = (0.50, 0.30, 0.96, 0.56) if meta["kind"] == "music" else (0.02, 0.75, 0.33, 0.87)
                roi_img = crop_zoom(img_feed, roi_box, zoom=2.5)
                roi_name = f"r{sid:05d}_music.jpg"
                cv2.imwrite(str(roi_dir / roi_name), roi_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                want_play = rng.choice([True, False])
                achieved = (meta["play"] == want_play)
                page_label = "music" if meta["kind"] == "music" else ("app_detail" if meta["kind"] == "stub" else meta["kind"].split("_")[0])
                q = (
                    "核验目标：音乐当前是否正在播放？（注意：播放/暂停键内部显示“两条竖线”表示正在播放，“三角形”表示已暂停）"
                    if want_play
                    else "核验目标：音乐当前是否已暂停？（注意：播放/暂停键内部显示“三角形”表示已暂停，“两条竖线”表示正在播放）"
                )
                records.append(make_verifier_record(
                    f"rois/{roi_name}",
                    q,
                    {
                        "status": "achieved" if achieved else "not_achieved",
                        "observed_page": page_label,
                        "observed_value": "playing" if meta["play"] else "paused",
                        "evidence": "播放/暂停键显示两条竖线，处于播放中" if meta["play"] else "播放/暂停键显示三角形，处于已暂停",
                    },
                    "verify_music_roi",
                ))

            # (c) Climate seat heating ROI verification (exact CSS-aligned fl vs fr seat cards!)
            if meta["kind"] == "climate":
                for seat_key, seat_cn, roi_box in (
                    ("fr", "副驾", (0.68, 0.11, 0.81, 0.42)),
                    ("fl", "主驾", (0.54, 0.11, 0.67, 0.42)),
                ):
                    if rng.random() < 0.75:
                        heat_lv, vent_lv, _ = meta["seats"][seat_key]
                        target_lv = rng.choice([1, 2, 3])
                        roi_img = crop_zoom(img_feed, roi_box, zoom=2.5)
                        roi_name = f"r{sid:05d}_{seat_key}.jpg"
                        cv2.imwrite(str(roi_dir / roi_name), roi_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        achieved = (heat_lv == target_lv)
                        records.append(make_verifier_record(
                            f"rois/{roi_name}",
                            f"核验目标：空调页{seat_cn}座椅加热是否已调到 {target_lv} 档？（注意区分橙红色加热按钮与蓝色通风按钮的角标数字）",
                            {
                                "status": "achieved" if achieved else "not_achieved",
                                "observed_page": "climate",
                                "observed_value": f"heat_{heat_lv}_vent_{vent_lv}",
                                "evidence": f"{seat_cn}座椅加热按钮当前为{heat_lv}档，通风按钮为{vent_lv}档",
                            },
                            f"verify_seat_{seat_key}",
                        ))

                # Climate power & driver temperature full-frame verification
                if rng.random() < 0.5:
                    records.append(make_verifier_record(
                        img_rel,
                        "核验目标：前排空调总开关是否已开启？",
                        {
                            "status": "achieved" if meta["c_on"] else "not_achieved",
                            "observed_page": "climate",
                            "observed_value": "ac_on" if meta["c_on"] else "ac_off",
                            "evidence": "前排空调开关高亮处于开启状态" if meta["c_on"] else "前排空调开关未高亮处于关闭状态",
                        },
                        "verify_climate_power",
                    ))
                if rng.random() < 0.5:
                    target_t = rng.choice([meta["tL"], 24.0, 25.0, 22.0])
                    records.append(make_verifier_record(
                        img_rel,
                        f"核验目标：主驾温度当前是否为 {target_t:.1f} 度？",
                        {
                            "status": "achieved" if abs(meta["tL"] - target_t) < 0.05 else "not_achieved",
                            "observed_page": "climate",
                            "observed_value": f"{meta['tL']:.1f}",
                            "evidence": f"主驾温度显示为 {meta['tL']:.1f}",
                        },
                        "verify_climate_temp",
                    ))
                if rng.random() < 0.5:
                    want_w = rng.choice([True, False])
                    records.append(make_verifier_record(
                        img_rel,
                        f"核验目标：方向盘加热图标当前是否处于{'高亮开启' if want_w else '未高亮关闭'}状态？",
                        {
                            "status": "achieved" if (meta["wheel"] == want_w) else "not_achieved",
                            "observed_page": "climate",
                            "observed_value": "wheel_on" if meta["wheel"] else "wheel_off",
                            "evidence": "方向盘加热图标高亮处于开启状态" if meta["wheel"] else "方向盘加热图标未高亮处于关闭状态",
                        },
                        "verify_wheel_heat",
                    ))

            # (d) Phone keypad & settings brightness verification
            if meta["kind"] == "phone_keypad" and rng.random() < 0.6:
                target_num = meta["phone_num"] if (meta["phone_num"] and rng.random() < 0.5) else "4000000107"
                records.append(make_verifier_record(
                    img_rel,
                    f"核验目标：拨号键盘顶部号码栏是否已完整输入 {target_num}？",
                    {
                        "status": "achieved" if meta["phone_num"] == target_num else "not_achieved",
                        "observed_page": "phone",
                        "observed_value": meta["phone_num"] or "empty",
                        "evidence": f"顶部号码栏当前显示为 {meta['phone_num'] or '请输入号码'}",
                    },
                    "verify_phone_num",
                ))
            if meta["kind"] == "settings" and meta["set_cat"] == "display" and meta["set_sub"] == "screen":
                records.append(make_verifier_record(
                    img_rel,
                    "核验目标：屏幕亮度一栏右侧的“自动”按钮是否处于关闭未高亮状态？",
                    {
                        "status": "achieved" if (not meta["bright_auto"]) else "not_achieved",
                        "observed_page": "settings",
                        "observed_value": "auto_on" if meta["bright_auto"] else "auto_off",
                        "evidence": "亮度右侧自动按钮已高亮开启" if meta["bright_auto"] else "亮度右侧自动按钮未高亮已关闭",
                    },
                    "verify_bright_auto",
                ))
                records.append(make_verifier_record(
                    img_rel,
                    "核验目标：自动亮度是否已关闭，且屏幕亮度在 35 到 45 之间？",
                    {
                        "status": "achieved" if (not meta["bright_auto"] and 35 <= meta["bright"] <= 45) else "not_achieved",
                        "observed_page": "settings",
                        "observed_value": f"bright_{meta['bright']}_auto_{int(meta['bright_auto'])}",
                        "evidence": f"亮度滑条为{meta['bright']}，自动按钮{'已开启' if meta['bright_auto'] else '已关闭'}",
                    },
                    "verify_display_bright",
                ))

        browser.close()
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-screens", type=int, default=1200)
    ap.add_argument("--samples-per-screen", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    html_uri = Path(args.html).resolve().as_uri()
    out_dir = Path(args.out).resolve()
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "rois").mkdir(parents=True, exist_ok=True)

    all_ids = list(range(args.num_screens))
    chunks = [all_ids[i::args.workers] for i in range(args.workers)]

    all_records: list[dict[str, Any]] = []
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(worker_render, wid, chunk, html_uri, out_dir, args.samples_per_screen, args.seed)
            for wid, chunk in enumerate(chunks)
            if chunk
        ]
        for fut in cf.as_completed(futs):
            all_records.extend(fut.result())

    rng = random.Random(args.seed)
    rng.shuffle(all_records)
    val_n = min(500, max(100, len(all_records) // 20))
    val_records = all_records[:val_n]
    train_records = all_records[val_n:]

    (out_dir / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_records), encoding="utf-8"
    )
    (out_dir / "val.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_records), encoding="utf-8"
    )

    n_g = sum(1 for r in all_records if r["task_type"] == "grounding")
    n_v = sum(1 for r in all_records if r["task_type"] == "verifier")
    stats = {
        "num_screens": args.num_screens,
        "total_samples": len(all_records),
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "grounding_samples": n_g,
        "verifier_samples": n_v,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
