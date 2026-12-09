"""Structured Subgoal Planner & Tracker for long-horizon car HMI instructions.

Compiles compound natural-language Chinese commands into typed SubgoalSpec items with:
- observable verification criteria
- target page prerequisites
- end-of-task hold flags
- cyclic / stepper / sequential action policies
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SubgoalSpec:
    subgoal_id: str
    clause: str
    goal_type: str  # toggle_state | cyclic_level | stepper_or_slider | open_page_or_app | sequential_input | generic
    action_prompt: str
    expected_page: str | None  # home | climate | music | phone | nav | apps | settings | app_detail | any_with_media | None
    target_entity: str
    desired_value: str
    verifier_key: str  # maps to narrowed visual verifier routine
    verifier_args: dict[str, Any] = field(default_factory=dict)
    must_hold_at_end: bool = True
    max_attempts: int = 6
    # Optional ordered sub-steps for multi-click navigation / dialing / settings
    nav_hint: str = ""


_SEPARATORS = re.compile(r"(?:[，,。；;]\s*(?:然后|再|接着|并且|并)|然后|接着|最后|并且|并)")


def _clean_clause(text: str) -> str:
    s = text.strip(" ，,。；;、")
    s = re.sub(r"^点击车机上的按钮[，,\s]*", "", s)
    return s.strip()


def compile_subgoals(instruction: str) -> list[SubgoalSpec]:
    """Compile a Chinese car HMI instruction into an ordered list of observable SubgoalSpecs."""
    raw = _clean_clause(instruction)
    specs: list[SubgoalSpec] = []
    idx = 0

    def add(spec: SubgoalSpec) -> None:
        nonlocal idx
        idx += 1
        spec.subgoal_id = f"sg_{idx:02d}_{spec.verifier_key}"
        specs.append(spec)

    # First check composite multi-clause sentences by splitting on sequential connectors
    # Keep tightly-coupled phrases together (e.g., "打开电话，在拨号键盘输入...并拨打", "打开导航，选择...并开始导航", "打开车辆设置，进入...")
    if re.search(r"拨号键盘输入\s*(\d+)", raw):
        m = re.search(r"拨号键盘输入\s*(\d+)", raw)
        digits = m.group(1) if m else ""
        add(SubgoalSpec(
            subgoal_id="", clause="打开电话", goal_type="open_page_or_app",
            action_prompt="点击“电话”按钮", expected_page="phone",
            target_entity="电话应用", desired_value="phone",
            verifier_key="page_check", verifier_args={"target_page": "phone"},
            must_hold_at_end=False, max_attempts=4, nav_hint="点击底栏的“电话”按钮",
        ))
        add(SubgoalSpec(
            subgoal_id="", clause="切换到拨号键盘", goal_type="open_page_or_app",
            action_prompt="点击电话页面的“拨号键盘”标签", expected_page="phone",
            target_entity="拨号键盘标签", desired_value="keypad",
            verifier_key="phone_keypad_ready", verifier_args={},
            must_hold_at_end=False, max_attempts=4, nav_hint="点击电话页左侧的“拨号键盘”标签",
        ))
        for pos, ch in enumerate(digits, 1):
            prefix = digits[:pos]
            add(SubgoalSpec(
                subgoal_id="", clause=f"输入号码第{pos}位({ch})", goal_type="sequential_input",
                action_prompt=f"点击拨号键盘上的“{ch}”键", expected_page="phone",
                target_entity=f"拨号键盘{ch}", desired_value=prefix,
                verifier_key="phone_digits", verifier_args={"expected_prefix": prefix},
                must_hold_at_end=False, max_attempts=4,
            ))
        if re.search(r"拨打|呼叫", raw):
            add(SubgoalSpec(
                subgoal_id="", clause="点击拨打", goal_type="toggle_state",
                action_prompt="点击“拨打”按钮", expected_page="phone",
                target_entity="拨打按钮", desired_value="calling",
                verifier_key="phone_calling", verifier_args={"expected_num": digits},
                must_hold_at_end=True, max_attempts=4,
            ))
        return specs

    if re.search(r"进入.{0,8}哨兵|开启哨兵模式", raw):
        add(SubgoalSpec(
            subgoal_id="", clause="打开车辆设置", goal_type="open_page_or_app",
            action_prompt="点击“车辆设置”按钮", expected_page="settings",
            target_entity="车辆设置", desired_value="settings",
            verifier_key="page_check", verifier_args={"target_page": "settings"},
            must_hold_at_end=False, max_attempts=4,
        ))
        add(SubgoalSpec(
            subgoal_id="", clause="进入安全分类", goal_type="open_page_or_app",
            action_prompt="点击设置左侧菜单里的“安全”", expected_page="settings",
            target_entity="设置-安全", desired_value="secure",
            verifier_key="text_visible", verifier_args={"expected_text": "哨兵模式", "page": "settings"},
            must_hold_at_end=False, max_attempts=4,
        ))
        add(SubgoalSpec(
            subgoal_id="", clause="开启哨兵模式", goal_type="toggle_state",
            action_prompt="点击“哨兵模式”一栏的“开启”", expected_page="settings",
            target_entity="哨兵模式", desired_value="on",
            verifier_key="settings_toggle", verifier_args={"label": "哨兵模式", "want_on": True},
            must_hold_at_end=True, max_attempts=4,
        ))
        return specs

    if re.search(r"打开导航.*(?:去公司|回家|充电站)", raw):
        dest_name = "去公司" if "公司" in raw else ("回家" if "回家" in raw else "充电站")
        route_opt = "最快" if "最快" in raw else ("少收费" if "少收费" in raw else "推荐")
        add(SubgoalSpec(
            subgoal_id="", clause="打开导航", goal_type="open_page_or_app",
            action_prompt="点击“导航”按钮", expected_page="nav",
            target_entity="导航应用", desired_value="nav",
            verifier_key="page_check", verifier_args={"target_page": "nav"},
            must_hold_at_end=False, max_attempts=4,
        ))
        add(SubgoalSpec(
            subgoal_id="", clause=f"选择{dest_name}", goal_type="open_page_or_app",
            action_prompt=f"点击“{dest_name}”按钮", expected_page="nav",
            target_entity=dest_name, desired_value="route",
            verifier_key="nav_stage", verifier_args={"stage": "route"},
            must_hold_at_end=False, max_attempts=4,
        ))
        if route_opt != "推荐":
            add(SubgoalSpec(
                subgoal_id="", clause=f"选择{route_opt}路线", goal_type="toggle_state",
                action_prompt=f"点击路线选项“{route_opt}”", expected_page="nav",
                target_entity=f"路线:{route_opt}", desired_value=route_opt,
                verifier_key="nav_opt", verifier_args={"opt_label": route_opt},
                must_hold_at_end=False, max_attempts=4,
            ))
        if "开始导航" in raw:
            add(SubgoalSpec(
                subgoal_id="", clause="开始导航", goal_type="toggle_state",
                action_prompt="点击“开始导航”按钮", expected_page="nav",
                target_entity="开始导航", desired_value="guide",
                verifier_key="nav_stage", verifier_args={"stage": "guide"},
                must_hold_at_end=True, max_attempts=4,
            ))
        return specs

    if re.search(r"自动亮度|屏幕亮度", raw):
        m_val = re.search(r"亮度调到\s*(\d+)", raw)
        target_b = int(m_val.group(1)) if m_val else 40
        add(SubgoalSpec(
            subgoal_id="", clause="打开车辆设置", goal_type="open_page_or_app",
            action_prompt="点击“车辆设置”按钮", expected_page="settings",
            target_entity="车辆设置", desired_value="settings",
            verifier_key="page_check", verifier_args={"target_page": "settings"},
            must_hold_at_end=False, max_attempts=4,
        ))
        add(SubgoalSpec(
            subgoal_id="", clause="进入显示设置", goal_type="open_page_or_app",
            action_prompt="点击设置左侧菜单里的“显示”", expected_page="settings",
            target_entity="设置-显示", desired_value="display",
            verifier_key="text_visible", verifier_args={"expected_text": "亮度", "page": "settings"},
            must_hold_at_end=False, max_attempts=4,
        ))
        if "关闭自动亮度" in raw:
            add(SubgoalSpec(
                subgoal_id="", clause="关闭自动亮度", goal_type="toggle_state",
                action_prompt="点击亮度滑条右侧的“自动”按钮以关闭自动亮度", expected_page="settings",
                target_entity="自动亮度", desired_value="off",
                verifier_key="bright_auto", verifier_args={"want_auto": False},
                must_hold_at_end=True, max_attempts=4,
            ))
        add(SubgoalSpec(
            subgoal_id="", clause=f"把屏幕亮度调到{target_b}左右", goal_type="stepper_or_slider",
            action_prompt=f"点击“亮度”滑条上约 {target_b}% 对应的位置，将屏幕亮度调到 {target_b} 左右",
            expected_page="settings", target_entity="亮度滑条", desired_value=str(target_b),
            verifier_key="bright_value", verifier_args={"target": target_b, "tol": 6},
            must_hold_at_end=True, max_attempts=5,
        ))
        return specs

    # General multi-clause splitting
    raw_clauses = [c.strip() for c in _SEPARATORS.split(raw) if c.strip()]
    if not raw_clauses:
        raw_clauses = [raw]

    # Secondary split on plain comma when clauses are distinct verbs
    clauses: list[str] = []
    for rc in raw_clauses:
        parts = [p.strip() for p in re.split(r"[，,]", rc) if p.strip()]
        clauses.extend(parts)

    in_climate_planned = False
    for cl in clauses:
        if not cl:
            continue

        # 1. Resume / play music
        if re.search(r"继续播放|播放音乐|恢复播放", cl):
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="toggle_state",
                action_prompt="点击“播放暂停”按钮", expected_page="any_with_media",
                target_entity="音乐播放状态", desired_value="playing",
                verifier_key="music_play", verifier_args={"want_play": True},
                must_hold_at_end=True, max_attempts=4,
                nav_hint="如果当前在空调全屏页看不到音乐卡片，先点底栏“桌面”或“音乐”",
            ))
            continue

        # 2. Pause music
        if re.search(r"暂停音乐|停止播放|暂停播放", cl):
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="toggle_state",
                action_prompt="点击“播放暂停”按钮", expected_page="any_with_media",
                target_entity="音乐播放状态", desired_value="paused",
                verifier_key="music_play", verifier_args={"want_play": False},
                must_hold_at_end=True, max_attempts=4,
            ))
            continue

        # 3. Return home
        if re.search(r"回到桌面|返回桌面|回到主页|返回首页", cl):
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="open_page_or_app",
                action_prompt="点击“桌面”按钮", expected_page="home",
                target_entity="桌面首页", desired_value="home",
                verifier_key="page_check", verifier_args={"target_page": "home"},
                must_hold_at_end=True, max_attempts=4,
            ))
            in_climate_planned = False
            continue

        # 4. Open weather app (MUST avoid display-only home weather card!)
        if re.search(r"天气", cl):
            add(SubgoalSpec(
                subgoal_id="", clause="打开应用中心", goal_type="open_page_or_app",
                action_prompt="点击“应用中心”按钮", expected_page="apps",
                target_entity="应用中心", desired_value="apps",
                verifier_key="page_check", verifier_args={"target_page": "apps"},
                must_hold_at_end=False, max_attempts=4,
                nav_hint="首页天气卡片仅作展示不可点击，请点击底栏最右侧的“应用中心”图标",
            ))
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="open_page_or_app",
                action_prompt="点击“天气”应用图标", expected_page="app_detail",
                target_entity="天气应用", desired_value="weather_app_open",
                verifier_key="weather_app", verifier_args={},
                must_hold_at_end=True, max_attempts=4,
            ))
            continue

        # 5. Open climate & turn ON climate power
        if re.search(r"打开空调|开启空调", cl):
            add(SubgoalSpec(
                subgoal_id="", clause="进入空调页面", goal_type="open_page_or_app",
                action_prompt="点击“空调”按钮", expected_page="climate",
                target_entity="空调页面", desired_value="climate",
                verifier_key="page_check", verifier_args={"target_page": "climate"},
                must_hold_at_end=False, max_attempts=4,
            ))
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="toggle_state",
                action_prompt="点击“前排空调开关”按钮", expected_page="climate",
                target_entity="前排空调总开关", desired_value="ac_on",
                verifier_key="climate_power", verifier_args={"want_on": True},
                must_hold_at_end=True, max_attempts=4,
            ))
            in_climate_planned = True
            continue

        # 6. Seat heating level (driver or passenger)
        m_seat = re.search(r"(副驾|主驾)[^\d]{0,6}(加热)[^\d]{0,6}([0-3])\s*档", cl)
        if m_seat:
            seat_cn = m_seat.group(1)
            seat_key = "fr" if seat_cn == "副驾" else "fl"
            lv = int(m_seat.group(3))
            if not in_climate_planned:
                add(SubgoalSpec(
                    subgoal_id="", clause="进入空调页面", goal_type="open_page_or_app",
                    action_prompt="点击“空调”按钮", expected_page="climate",
                    target_entity="空调页面", desired_value="climate",
                    verifier_key="page_check", verifier_args={"target_page": "climate"},
                    must_hold_at_end=False, max_attempts=4,
                ))
                in_climate_planned = True
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="cyclic_level",
                action_prompt=f"点击“{seat_cn}座椅加热”按钮", expected_page="climate",
                target_entity=f"{seat_cn}座椅加热", desired_value=f"{lv}档",
                verifier_key="seat_heat", verifier_args={"seat": seat_key, "seat_cn": seat_cn, "level": lv},
                must_hold_at_end=True, max_attempts=6,
                nav_hint=f"注意：只点空调页右侧座椅俯视图中{seat_cn}卡片的加热图标，不要点底栏主驾加热或通风图标",
            ))
            continue

        # 7. Driver / Passenger temperature stepper
        m_temp = re.search(r"(主驾|副驾)温度[^\d]{0,6}(\d+(?:\.\d+)?)\s*度", cl)
        if m_temp:
            side_cn = m_temp.group(1)
            target_t = float(m_temp.group(2))
            if not in_climate_planned:
                add(SubgoalSpec(
                    subgoal_id="", clause="进入空调页面", goal_type="open_page_or_app",
                    action_prompt="点击“空调”按钮", expected_page="climate",
                    target_entity="空调页面", desired_value="climate",
                    verifier_key="page_check", verifier_args={"target_page": "climate"},
                    must_hold_at_end=False, max_attempts=4,
                ))
                in_climate_planned = True
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="stepper_or_slider",
                action_prompt=f"点击“{side_cn}温度加”按钮", expected_page="climate",
                target_entity=f"{side_cn}温度", desired_value=f"{target_t:.1f}",
                verifier_key="climate_temp", verifier_args={"side": "tL" if side_cn == "主驾" else "tR", "side_cn": side_cn, "target": target_t},
                must_hold_at_end=True, max_attempts=6,
            ))
            continue

        # 8. Steering wheel heating
        if re.search(r"方向盘加热", cl):
            want_on = not bool(re.search(r"关闭|关掉", cl))
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="toggle_state",
                action_prompt="点击“方向盘加热”按钮", expected_page="climate" if in_climate_planned else None,
                target_entity="方向盘加热", desired_value="on" if want_on else "off",
                verifier_key="wheel_heat", verifier_args={"want_on": want_on},
                must_hold_at_end=True, max_attempts=4,
            ))
            continue

        # 9. Generic fallback clause
        add(SubgoalSpec(
            subgoal_id="", clause=cl, goal_type="generic",
            action_prompt=cl, expected_page=None,
            target_entity=cl, desired_value="done",
            verifier_key="generic", verifier_args={"clause": cl},
            must_hold_at_end=True, max_attempts=4,
        ))

    return specs
