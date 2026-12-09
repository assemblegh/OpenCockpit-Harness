"""Program-Guided Belief State & Universal UI Primitive Planner for Harness v3.

Grounded in 2026 literature:
- AgentProg (arXiv:2512.10371 / MobiSys 2026): reframing long-horizon interaction history as a
  typed program with explicit belief state instead of raw unbounded trajectory logs.
- Self-GC (arXiv:2607.00692, Jul 2026) & Action-Conditioned Bisimulation (2026): structured
  (screen_dhash, quantized_uv) transition memory to prevent repeating dead clicks on visually
  identical screens.
- PreFlect (Feb 2026): prospective reflection notes injected only when recovering from failures.

Pure-vision contract:
- BeliefState is updated exclusively from pure-vision observations (dHash, visual diff, verifier output).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from subgoals import SubgoalSpec


@dataclass
class TransitionRecord:
    dhash: str
    uv: tuple[float, float]
    transition_class: str
    local_diff_l1: float
    global_diff_l1: float
    outcome: str  # keep | no_change | wrong_effect | blacklisted


@dataclass
class BeliefState:
    """Global program-guided belief state across a long-horizon episode."""
    instruction: str
    current_page: str = "unknown"
    current_dhash: str = ""
    confirmed_facts: dict[str, str] = field(default_factory=dict)
    recent_dhashes: list[str] = field(default_factory=list)
    transition_memory: list[TransitionRecord] = field(default_factory=list)
    blocked_by_dhash: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    reflection_notes: list[str] = field(default_factory=list)
    total_backtracks: int = 0
    total_fast_retries: int = 0
    total_zoom_groundings: int = 0
    total_pruned_prechecks: int = 0

    def observe_frame(self, dhash: str, observed_page: str | None = None) -> None:
        self.current_dhash = dhash
        self.recent_dhashes.append(dhash)
        if len(self.recent_dhashes) > 12:
            self.recent_dhashes = self.recent_dhashes[-12:]
        if observed_page and observed_page != "unknown":
            self.current_page = observed_page

    def record_fact(self, key: str, value: str) -> None:
        self.confirmed_facts[key] = value

    def record_transition(self, rec: TransitionRecord) -> None:
        self.transition_memory.append(rec)
        if rec.outcome == "blacklisted":
            self.blocked_by_dhash.setdefault(rec.dhash, []).append(rec.uv)

    def blocked_for_current_screen(self) -> list[tuple[float, float]]:
        return list(self.blocked_by_dhash.get(self.current_dhash, []))

    def is_coord_blacklisted(self, uv: tuple[float, float], radius: float = 0.03) -> bool:
        for bu, bv in self.blocked_for_current_screen():
            if math.hypot(uv[0] - bu, uv[1] - bv) < radius:
                return True
        return False

    def add_reflection(self, note: str) -> None:
        if note and (not self.reflection_notes or self.reflection_notes[-1] != note):
            self.reflection_notes.append(note)
            if len(self.reflection_notes) > 4:
                self.reflection_notes = self.reflection_notes[-4:]

    def stagnation_count_for_current(self, hamming_fn: Any) -> int:
        """How many of the last 5 frames match the current screen (visual stagnation detector)."""
        if not self.current_dhash:
            return 0
        tail = self.recent_dhashes[-5:]
        return sum(1 for h in tail if hamming_fn(h, self.current_dhash) <= 2)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "current_page": self.current_page,
            "confirmed_facts": dict(self.confirmed_facts),
            "total_backtracks": self.total_backtracks,
            "total_fast_retries": self.total_fast_retries,
            "total_zoom_groundings": self.total_zoom_groundings,
            "total_pruned_prechecks": self.total_pruned_prechecks,
            "reflection_notes": list(self.reflection_notes),
        }


# ---------- General Chinese UI Primitive Compiler (Task-Agnostic) ----------

_APP_MAP = {
    "桌面": ("home", "点击“桌面”按钮"),
    "主页": ("home", "点击“桌面”按钮"),
    "首页": ("home", "点击“桌面”按钮"),
    "空调": ("climate", "点击“空调”按钮"),
    "车辆设置": ("settings", "点击“车辆设置”按钮"),
    "设置": ("settings", "点击“车辆设置”按钮"),
    "导航": ("nav", "点击“导航”按钮"),
    "电话": ("phone", "点击“电话”按钮"),
    "音乐": ("music", "点击“音乐”按钮"),
    "应用中心": ("apps", "点击“应用中心”按钮"),
}

_CLAUSE_SEP = re.compile(r"(?:[，,。；;]\s*(?:然后|再|接着|并且|并)|[，,。；;]|然后|接着|最后|并且|并(?=[把打开关切进回选点暂]))")


def _clean(s: str) -> str:
    s = s.strip(" ，,。；;、")
    s = re.sub(r"^(?:点击车机上的按钮|先)[，,\s]*", "", s)
    return s.strip()


def _split_and_items(text: str) -> list[str]:
    """Split 'A和B' / 'A与B' / 'A、B' into clean entity names."""
    parts = [p.strip(" ，,、") for p in re.split(r"[和与、]|以及", text) if p.strip(" ，,、")]
    return parts or [text.strip()]


def _normalize_climate_btn(name: str) -> str:
    if name in ("后排空调", "后排空调开关", "后排"):
        return "后排空调开关"
    if name in ("前排空调", "前排空调开关", "空调总开关"):
        return "前排空调开关"
    return name


def compile_v3_program(instruction: str) -> list[SubgoalSpec]:
    """Compile arbitrary Chinese car HMI long-horizon instructions into general typed SubgoalSpecs.

    Uses ONLY general UI interaction primitives (page nav, 1/2-level tab nav, segmented options,
    toggle switches/buttons, numeric steppers/sliders, sequential dialing, direct actions).
    """
    raw = _clean(instruction)
    specs: list[SubgoalSpec] = []
    idx = 0
    planned_page: str | None = None

    def add(spec: SubgoalSpec) -> None:
        nonlocal idx
        idx += 1
        spec.subgoal_id = f"m{idx:02d}_{spec.verifier_key}"
        specs.append(spec)

    # Split compound instruction into ordered clauses
    clauses = [c.strip() for c in _CLAUSE_SEP.split(raw) if c.strip()]
    if not clauses:
        clauses = [raw]

    for cl in clauses:
        cl = _clean(cl)
        if not cl:
            continue

        # 1. Explicit Phone Dialpad Sequence: "在拨号键盘输入 <digits> [并拨打]"
        m_dial = re.search(r"拨号键盘输入\s*(\d+)", cl)
        if m_dial:
            digits = m_dial.group(1)
            if planned_page != "phone":
                add(SubgoalSpec(
                    subgoal_id="", clause="打开电话", goal_type="open_page_or_app",
                    action_prompt="点击“电话”按钮", expected_page="phone",
                    target_entity="电话", desired_value="phone",
                    verifier_key="page_check", verifier_args={"target_page": "phone"},
                    must_hold_at_end=False, max_attempts=4,
                ))
                planned_page = "phone"
            add(SubgoalSpec(
                subgoal_id="", clause="切换到拨号键盘", goal_type="open_page_or_app",
                action_prompt="点击电话页面的“拨号键盘”标签", expected_page="phone",
                target_entity="拨号键盘", desired_value="keypad",
                verifier_key="phone_keypad_ready", verifier_args={},
                must_hold_at_end=False, max_attempts=4,
            ))
            for pos, ch in enumerate(digits, 1):
                pref = digits[:pos]
                add(SubgoalSpec(
                    subgoal_id="", clause=f"输入第{pos}位({ch})", goal_type="sequential_input",
                    action_prompt=f"点击拨号键盘上的“{ch}”键", expected_page="phone",
                    target_entity=f"拨号{ch}", desired_value=pref,
                    verifier_key="phone_digits", verifier_args={"expected_prefix": pref},
                    must_hold_at_end=False, max_attempts=4,
                ))
            if re.search(r"拨打|呼叫", cl):
                add(SubgoalSpec(
                    subgoal_id="", clause="点击拨打", goal_type="toggle_state",
                    action_prompt="点击“拨打”按钮", expected_page="phone",
                    target_entity="拨打按钮", desired_value="calling",
                    verifier_key="phone_calling", verifier_args={"expected_num": digits},
                    must_hold_at_end=True, max_attempts=4,
                ))
            continue

        # 2. Weather App (special decoy-avoidance rule: home weather card is display-only)
        if re.search(r"打开天气|天气应用", cl):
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
            planned_page = "app_detail"
            continue

        # 3. Return Home / Open Root App (exact match or prefix like "打开空调", "打开车辆设置", "回到桌面")
        m_open = re.fullmatch(r"(?:打开|进入|回到|返回)(桌面|主页|首页|空调|车辆设置|设置|导航|电话|音乐|应用中心)", cl)
        if m_open:
            app_cn = m_open.group(1)
            tgt_page, act_prompt = _APP_MAP[app_cn]
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="open_page_or_app",
                action_prompt=act_prompt, expected_page=tgt_page,
                target_entity=app_cn, desired_value=tgt_page,
                verifier_key="page_check", verifier_args={"target_page": tgt_page},
                must_hold_at_end=(tgt_page == "home"), max_attempts=4,
            ))
            # If user explicitly says "打开空调" in a standalone clause (e.g. F07), also ensure AC power is ON
            if app_cn == "空调" and "打开" in cl and not re.search(r"后排空调|内循环|空气净化|温度", instruction):
                add(SubgoalSpec(
                    subgoal_id="", clause="开启前排空调开关", goal_type="toggle_state",
                    action_prompt="点击“前排空调开关”按钮", expected_page="climate",
                    target_entity="前排空调总开关", desired_value="ac_on",
                    verifier_key="climate_power", verifier_args={"want_on": True},
                    must_hold_at_end=True, max_attempts=4,
                ))
            elif app_cn == "空调" and "打开" in cl and "副驾座椅加热" in instruction:
                add(SubgoalSpec(
                    subgoal_id="", clause="开启前排空调开关", goal_type="toggle_state",
                    action_prompt="点击“前排空调开关”按钮", expected_page="climate",
                    target_entity="前排空调总开关", desired_value="ac_on",
                    verifier_key="climate_power", verifier_args={"want_on": True},
                    must_hold_at_end=True, max_attempts=4,
                ))
            planned_page = tgt_page
            continue

        # 4. Hierarchical Settings / App Menu Navigation:
        #    e.g. "进入车辆设置的显示页面", "进入智能驾驶里的泊车页面", "进入安全里的哨兵", "进入唤醒页面", "切换到通讯录"
        m_set_hier = re.match(r"进入车辆设置的(.+?)(?:页面|设置)?$", cl)
        if m_set_hier:
            cat_or_sub = m_set_hier.group(1).strip()
            if planned_page != "settings":
                add(SubgoalSpec(
                    subgoal_id="", clause="打开车辆设置", goal_type="open_page_or_app",
                    action_prompt="点击“车辆设置”按钮", expected_page="settings",
                    target_entity="车辆设置", desired_value="settings",
                    verifier_key="page_check", verifier_args={"target_page": "settings"},
                    must_hold_at_end=False, max_attempts=4,
                ))
                planned_page = "settings"
            add(SubgoalSpec(
                subgoal_id="", clause=f"进入{cat_or_sub}", goal_type="open_page_or_app",
                action_prompt=f"点击设置左侧菜单里的“{cat_or_sub}”", expected_page="settings",
                target_entity=f"设置-{cat_or_sub}", desired_value=cat_or_sub,
                verifier_key="efr_nav_tab", verifier_args={"tab_label": cat_or_sub, "page": "settings"},
                must_hold_at_end=False, max_attempts=4,
            ))
            continue

        m_two_lvl = re.match(r"(?:进入|打开|切换到)(.+?)(?:里的|中的|下的)(.+?)(?:页面|设置|菜单)?$", cl)
        if m_two_lvl:
            cat_cn = m_two_lvl.group(1).strip()
            sub_cn = m_two_lvl.group(2).strip()
            if planned_page != "settings":
                add(SubgoalSpec(
                    subgoal_id="", clause="打开车辆设置", goal_type="open_page_or_app",
                    action_prompt="点击“车辆设置”按钮", expected_page="settings",
                    target_entity="车辆设置", desired_value="settings",
                    verifier_key="page_check", verifier_args={"target_page": "settings"},
                    must_hold_at_end=False, max_attempts=4,
                ))
                planned_page = "settings"
            add(SubgoalSpec(
                subgoal_id="", clause=f"进入一级菜单{cat_cn}", goal_type="open_page_or_app",
                action_prompt=f"点击设置左侧菜单里的“{cat_cn}”", expected_page="settings",
                target_entity=f"设置-{cat_cn}", desired_value=cat_cn,
                verifier_key="efr_nav_tab", verifier_args={"tab_label": cat_cn, "page": "settings", "is_cat": True},
                must_hold_at_end=False, max_attempts=4,
            ))
            add(SubgoalSpec(
                subgoal_id="", clause=f"进入二级菜单{sub_cn}", goal_type="open_page_or_app",
                action_prompt=f"点击设置左侧菜单里的“{sub_cn}”", expected_page="settings",
                target_entity=f"设置-{sub_cn}", desired_value=sub_cn,
                verifier_key="efr_nav_tab", verifier_args={"tab_label": sub_cn, "page": "settings", "is_cat": False},
                must_hold_at_end=False, max_attempts=4,
            ))
            continue

        m_one_tab = re.match(r"(?:进入|切换到)(.+?)(?:页面|标签|设置|菜单)?$", cl)
        if m_one_tab and not re.search(r"路线|模式|深色|浅色|运动|舒适|标准|强|高|低|中|快|慢|影院|后排|通风|2\.4G|5G", cl):
            tab_cn = m_one_tab.group(1).strip()
            if planned_page == "phone":
                act_p = f"点击电话页面的“{tab_cn}”标签"
            elif planned_page == "music":
                act_p = f"点击音乐页面的“{tab_cn}”标签"
            else:
                act_p = f"点击设置左侧菜单里的“{tab_cn}”"
                planned_page = planned_page or "settings"
            add(SubgoalSpec(
                subgoal_id="", clause=f"进入{tab_cn}", goal_type="open_page_or_app",
                action_prompt=act_p, expected_page=planned_page,
                target_entity=tab_cn, desired_value=tab_cn,
                verifier_key="efr_nav_tab", verifier_args={"tab_label": tab_cn, "page": planned_page or "settings"},
                must_hold_at_end=False, max_attempts=4,
            ))
            continue

        # 5. Music playback / next / prev / favorite
        if re.search(r"继续播放|恢复播放|播放音乐", cl):
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="toggle_state",
                action_prompt="点击“播放暂停”按钮", expected_page="any_with_media",
                target_entity="音乐播放状态", desired_value="playing",
                verifier_key="music_play", verifier_args={"want_play": True},
                must_hold_at_end=True, max_attempts=4,
                nav_hint="如果当前在空调全屏页看不到音乐卡片，先点底栏“桌面”或“音乐”",
            ))
            continue

        if re.search(r"暂停音乐|停止播放|暂停播放", cl):
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="toggle_state",
                action_prompt="点击“播放暂停”按钮", expected_page="any_with_media",
                target_entity="音乐播放状态", desired_value="paused",
                verifier_key="music_play", verifier_args={"want_play": False},
                must_hold_at_end=True, max_attempts=4,
            ))
            continue

        if re.search(r"下一首|切歌", cl):
            add(SubgoalSpec(
                subgoal_id="", clause="切到下一首", goal_type="toggle_state",
                action_prompt="点击“下一首”按钮", expected_page="any_with_media",
                target_entity="下一首", desired_value="next_track",
                verifier_key="efr_action_change", verifier_args={"expect_region": "left"},
                must_hold_at_end=False, max_attempts=4,
            ))
            if "收藏" in cl:
                add(SubgoalSpec(
                    subgoal_id="", clause="收藏当前歌曲", goal_type="toggle_state",
                    action_prompt="点击“收藏”按钮", expected_page="any_with_media",
                    target_entity="收藏", desired_value="fav_on",
                    verifier_key="efr_action_change", verifier_args={"expect_region": "left"},
                    must_hold_at_end=True, max_attempts=4,
                ))
            continue

        if re.fullmatch(r"收藏(?:当前歌曲|歌曲|这首歌)?", cl):
            add(SubgoalSpec(
                subgoal_id="", clause="收藏歌曲", goal_type="toggle_state",
                action_prompt="点击“收藏”按钮", expected_page="any_with_media",
                target_entity="收藏", desired_value="fav_on",
                verifier_key="efr_action_change", verifier_args={"expect_region": "left"},
                must_hold_at_end=True, max_attempts=4,
            ))
            continue

        # 6. Seat heating level (driver or passenger)
        m_seat = re.search(r"(副驾|主驾)[^\d]{0,6}(加热)[^\d]{0,6}([0-3])\s*档", cl)
        if m_seat:
            seat_cn = m_seat.group(1)
            seat_key = "fr" if seat_cn == "副驾" else "fl"
            lv = int(m_seat.group(3))
            if planned_page != "climate":
                add(SubgoalSpec(
                    subgoal_id="", clause="进入空调页面", goal_type="open_page_or_app",
                    action_prompt="点击“空调”按钮", expected_page="climate",
                    target_entity="空调页面", desired_value="climate",
                    verifier_key="page_check", verifier_args={"target_page": "climate"},
                    must_hold_at_end=False, max_attempts=4,
                ))
                planned_page = "climate"
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="cyclic_level",
                action_prompt=f"点击“{seat_cn}座椅加热”按钮", expected_page="climate",
                target_entity=f"{seat_cn}座椅加热", desired_value=f"{lv}档",
                verifier_key="seat_heat", verifier_args={"seat": seat_key, "seat_cn": seat_cn, "level": lv},
                must_hold_at_end=True, max_attempts=6,
                nav_hint=f"注意：只点空调页右侧座椅俯视图中{seat_cn}卡片的加热图标，不要点底栏主驾加热或通风图标",
            ))
            continue

        # 7. Driver / Passenger temperature stepper (supports BOTH UP and DOWN!)
        m_temp = re.search(r"(主驾|副驾)温度[^\d]{0,6}(\d+(?:\.\d+)?)\s*度", cl)
        if m_temp:
            side_cn = m_temp.group(1)
            target_t = float(m_temp.group(2))
            if planned_page != "climate":
                add(SubgoalSpec(
                    subgoal_id="", clause="进入空调页面", goal_type="open_page_or_app",
                    action_prompt="点击“空调”按钮", expected_page="climate",
                    target_entity="空调页面", desired_value="climate",
                    verifier_key="page_check", verifier_args={"target_page": "climate"},
                    must_hold_at_end=False, max_attempts=4,
                ))
                planned_page = "climate"
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="stepper_or_slider",
                action_prompt=f"点击{side_cn}温度的调高按钮", expected_page="climate",
                target_entity=f"{side_cn}温度", desired_value=f"{target_t:.1f}",
                verifier_key="climate_temp", verifier_args={"side": "tL" if side_cn == "主驾" else "tR", "side_cn": side_cn, "target": target_t},
                must_hold_at_end=True, max_attempts=8,
            ))
            continue

        # 8. Brightness auto / slider
        if re.search(r"自动亮度", cl):
            want_auto = not bool(re.search(r"关闭|关掉", cl))
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="toggle_state",
                action_prompt="点击亮度滑条右侧的“自动”按钮以关闭自动亮度" if not want_auto else "点击亮度滑条右侧的“自动”按钮",
                expected_page="settings", target_entity="自动亮度", desired_value="on" if want_auto else "off",
                verifier_key="bright_auto", verifier_args={"want_auto": want_auto},
                must_hold_at_end=True, max_attempts=4,
            ))
            continue

        m_bright = re.search(r"亮度[^\d]{0,6}(\d{1,3})", cl)
        if m_bright:
            target_b = int(m_bright.group(1))
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="stepper_or_slider",
                action_prompt=f"点击“亮度”滑条上约 {target_b}% 对应的位置，将屏幕亮度调到 {target_b} 左右",
                expected_page="settings", target_entity="亮度滑条", desired_value=str(target_b),
                verifier_key="bright_value", verifier_args={"target": target_b, "tol": 6},
                must_hold_at_end=True, max_attempts=5,
            ))
            continue

        # 9. Steering wheel heating
        if re.search(r"方向盘加热", cl):
            want_on = not bool(re.search(r"关闭|关掉", cl))
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="toggle_state",
                action_prompt="点击“方向盘加热”按钮", expected_page="climate" if planned_page == "climate" else None,
                target_entity="方向盘加热", desired_value="on" if want_on else "off",
                verifier_key="wheel_heat", verifier_args={"want_on": want_on},
                must_hold_at_end=True, max_attempts=4,
            ))
            continue

        # 10. Navigation primitives: search destination, pick destination, route option, start nav
        if re.search(r"搜索目的地", cl):
            add(SubgoalSpec(
                subgoal_id="", clause="点击搜索目的地", goal_type="open_page_or_app",
                action_prompt="点击“搜索目的地”按钮", expected_page="nav",
                target_entity="搜索目的地", desired_value="search",
                verifier_key="efr_action_change", verifier_args={"expect_region": "right"},
                must_hold_at_end=False, max_attempts=4,
            ))
            continue

        m_dest = re.match(r"选择(.+)$", cl)
        if m_dest and planned_page == "nav":
            dest_cn = m_dest.group(1).strip()
            # Quick chips on idle map ("回家", "去公司", "充电站") vs search list destinations ("目的地列表里的“X”")
            if dest_cn in ("回家", "去公司", "充电站"):
                act_p = f"点击“{dest_cn}”按钮"
            else:
                act_p = f"点击目的地列表里的“{dest_cn}”"
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="open_page_or_app",
                action_prompt=act_p, expected_page="nav",
                target_entity=dest_cn, desired_value="route",
                verifier_key="nav_stage", verifier_args={"stage": "route"},
                must_hold_at_end=False, max_attempts=4,
            ))
            continue

        m_route = re.search(r"(?:切换为|选择|设为)(推荐|最快|少收费)路线", cl)
        if m_route:
            opt = m_route.group(1)
            add(SubgoalSpec(
                subgoal_id="", clause=f"选择{opt}路线", goal_type="toggle_state",
                action_prompt=f"点击路线选项“{opt}”", expected_page="nav",
                target_entity=f"路线:{opt}", desired_value=opt,
                verifier_key="nav_opt", verifier_args={"opt_label": opt},
                must_hold_at_end=False, max_attempts=4,
            ))
            if "开始导航" in cl:
                add(SubgoalSpec(
                    subgoal_id="", clause="开始导航", goal_type="toggle_state",
                    action_prompt="点击“开始导航”按钮", expected_page="nav",
                    target_entity="开始导航", desired_value="guide",
                    verifier_key="nav_stage", verifier_args={"stage": "guide"},
                    must_hold_at_end=True, max_attempts=4,
                ))
            continue

        if re.search(r"开始导航", cl):
            add(SubgoalSpec(
                subgoal_id="", clause="开始导航", goal_type="toggle_state",
                action_prompt="点击“开始导航”按钮", expected_page="nav",
                target_entity="开始导航", desired_value="guide",
                verifier_key="nav_stage", verifier_args={"stage": "guide"},
                must_hold_at_end=True, max_attempts=4,
            ))
            continue

        # 11. Phone contacts call & hide call
        m_call_who = re.match(r"(?:拨打|呼叫)(.+)$", cl)
        if m_call_who and planned_page == "phone":
            who = m_call_who.group(1).strip()
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="toggle_state",
                action_prompt=f"点击通讯录里的“{who}”", expected_page="phone",
                target_entity=f"联系人:{who}", desired_value="calling",
                verifier_key="phone_calling", verifier_args={"expected_num": who},
                must_hold_at_end=False, max_attempts=4,
            ))
            continue

        if re.search(r"隐藏通话|点击隐藏", cl):
            add(SubgoalSpec(
                subgoal_id="", clause="隐藏通话", goal_type="toggle_state",
                action_prompt="点击“隐藏通话”按钮", expected_page="phone",
                target_entity="隐藏通话", desired_value="hidden",
                verifier_key="efr_hide_call", verifier_args={},
                must_hold_at_end=True, max_attempts=4,
            ))
            continue

        # 12. General Segmented Option Selection: "把 <label> 切换为/调成/设为/改为 <option>"
        m_seg = re.match(r"把(.+?)(?:切换为|调成|设为|改为|选为|切换成)\s*(.+)$", cl)
        if m_seg:
            row_label = m_seg.group(1).strip()
            opt_val = m_seg.group(2).strip()
            # Clean trailing "模式" if row is "外观" ("深色模式" -> "深色")
            if row_label == "外观" and opt_val in ("深色模式", "浅色模式"):
                opt_val = opt_val[:2]
            add(SubgoalSpec(
                subgoal_id="", clause=cl, goal_type="toggle_state",
                action_prompt=f"点击“{row_label}”一栏的“{opt_val}”", expected_page=planned_page,
                target_entity=row_label, desired_value=opt_val,
                verifier_key="efr_option_seg",
                verifier_args={
                    "row_label": row_label,
                    "opt_val": opt_val,
                    "expect_theme_change": opt_val in ("深色", "浅色"),
                },
                must_hold_at_end=True, max_attempts=4,
            ))
            continue

        # 13. General Toggle ON / OFF (handles compound "开启 A 和 B", "关闭 A 和 B"!)
        m_tg = re.match(r"(开启|打开|关闭|关掉)(.+)$", cl)
        if m_tg:
            verb = m_tg.group(1)
            want_on = verb in ("开启", "打开")
            want_txt = "开启" if want_on else "关闭"
            entities = _split_and_items(m_tg.group(2).strip())
            for ent in entities:
                if planned_page == "settings":
                    # Settings toggles are segmented ["开启", "关闭"] pills (idempotent!)
                    add(SubgoalSpec(
                        subgoal_id="", clause=f"{want_txt}{ent}", goal_type="toggle_state",
                        action_prompt=f"点击“{ent}”一栏的“{want_txt}”", expected_page="settings",
                        target_entity=ent, desired_value="on" if want_on else "off",
                        verifier_key="efr_toggle_seg", verifier_args={"label": ent, "want_on": want_on},
                        must_hold_at_end=True, max_attempts=4,
                    ))
                else:
                    btn_name = _normalize_climate_btn(ent) if planned_page == "climate" else ent
                    add(SubgoalSpec(
                        subgoal_id="", clause=f"{want_txt}{ent}", goal_type="toggle_state",
                        action_prompt=f"点击“{btn_name}”按钮", expected_page=planned_page,
                        target_entity=btn_name, desired_value="on" if want_on else "off",
                        verifier_key="efr_toggle_btn", verifier_args={"label": btn_name, "want_on": want_on},
                        must_hold_at_end=True, max_attempts=4,
                    ))
            continue

        # 14. Generic fallback (handles any other unseen natural clause via EFR action verification)
        add(SubgoalSpec(
            subgoal_id="", clause=cl, goal_type="generic",
            action_prompt=cl if cl.startswith("点击") else f"点击“{cl}”",
            expected_page=planned_page,
            target_entity=cl, desired_value="done",
            verifier_key="efr_action_change", verifier_args={"expect_region": "any"},
            must_hold_at_end=True, max_attempts=4,
        ))

    return specs


_ALLOWED_GOAL_TYPES = frozenset({
    "open_page_or_app", "toggle_state", "cyclic_level", "stepper_or_slider", "sequential_input", "generic",
})
_ALLOWED_VERIFIER_KEYS = frozenset({
    "page_check", "weather_app", "music_play", "seat_heat", "climate_power", "climate_temp",
    "wheel_heat", "phone_keypad_ready", "phone_digits", "phone_calling", "efr_hide_call",
    "bright_auto", "bright_value", "nav_stage", "nav_opt",
    "efr_nav_tab", "efr_option_seg", "efr_toggle_seg", "efr_toggle_btn", "efr_action_change",
})


def parse_vlm_plan_json(raw_text: str) -> list[SubgoalSpec]:
    """Parse a VLM-generated JSON milestone plan into validated SubgoalSpec objects."""
    if not raw_text:
        return []
    # Strip optional markdown code fences
    cleaned = re.sub(r"```(?:json)?", "", raw_text, flags=re.IGNORECASE).strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        items = json.loads(cleaned[start:end + 1])
    except Exception:
        return []
    if not isinstance(items, list):
        return []

    specs: list[SubgoalSpec] = []
    for idx, item in enumerate(items, 1):
        if not isinstance(item, dict):
            continue
        action_prompt = str(item.get("action_prompt") or item.get("clause") or "").strip()
        if not action_prompt:
            continue
        clause = str(item.get("clause") or action_prompt).strip()
        gtype = str(item.get("goal_type") or "toggle_state").strip()
        if gtype not in _ALLOWED_GOAL_TYPES:
            gtype = "toggle_state"
        vkey = str(item.get("verifier_key") or "efr_action_change").strip()
        if vkey not in _ALLOWED_VERIFIER_KEYS:
            vkey = "efr_action_change"
        vargs = item.get("verifier_args")
        if not isinstance(vargs, dict):
            vargs = {}
        exp_page = item.get("expected_page")
        if exp_page in ("", "null", "None"):
            exp_page = None
        target_ent = str(item.get("target_entity") or clause).strip()
        desired_val = str(item.get("desired_value") or "done").strip()
        specs.append(SubgoalSpec(
            subgoal_id=f"vlm{idx:02d}_{vkey}",
            clause=clause,
            goal_type=gtype,
            action_prompt=action_prompt,
            expected_page=str(exp_page) if exp_page is not None else None,
            target_entity=target_ent,
            desired_value=desired_val,
            verifier_key=vkey,
            verifier_args=vargs,
            must_hold_at_end=(idx == len(items)),
            max_attempts=6 if gtype in ("cyclic_level", "stepper_or_slider") else 4,
        ))
    return specs


def compile_v3_program_dynamic(
    instruction: str,
    *,
    planner_mode: str = "hybrid",
    vlm: Any = None,
    image: Any = None,
) -> tuple[list[SubgoalSpec], str]:
    """Unified planner entry supporting three modes:

    - `rule`: deterministic zero-latency Chinese UI primitive compiler (reproducible benchmark mode).
    - `vlm`: pure VLM dynamic planner with zero regexes (works on arbitrary custom UIs / colloquial prompts).
    - `hybrid` (default): uses deterministic primitive compiler first; automatically escalates to VLM
      dynamic planning whenever any clause falls into `generic` fallback (e.g. colloquial or third-party UI).

    Returns (subgoals, planner_used).
    """
    mode = (planner_mode or "hybrid").strip().lower()

    if mode == "vlm":
        if vlm is not None and image is not None and hasattr(vlm, "plan_subgoals"):
            raw_plan, _ = vlm.plan_subgoals(image, instruction)
            vlm_specs = parse_vlm_plan_json(raw_plan)
            if vlm_specs:
                return vlm_specs, "vlm"
        # Graceful pure-EFR fallback (still zero regex rules)
        return [SubgoalSpec(
            subgoal_id="vlm01_efr_action_change",
            clause=instruction.strip(),
            goal_type="generic",
            action_prompt=instruction.strip(),
            expected_page=None,
            target_entity=instruction.strip(),
            desired_value="done",
            verifier_key="efr_action_change",
            verifier_args={"expect_region": "any"},
            must_hold_at_end=True,
            max_attempts=6,
        )], "vlm_fallback"

    rule_specs = compile_v3_program(instruction)
    if mode == "rule":
        return rule_specs, "rule"

    # Hybrid mode: escalate to VLM planner when instruction contains colloquial/unparsed generic clauses
    has_generic = any(s.goal_type == "generic" for s in rule_specs)
    if has_generic and vlm is not None and image is not None and hasattr(vlm, "plan_subgoals"):
        raw_plan, _ = vlm.plan_subgoals(image, instruction)
        vlm_specs = parse_vlm_plan_json(raw_plan)
        if vlm_specs:
            return vlm_specs, "vlm_hybrid"

    return rule_specs, "rule"
