"""Self-Developed Pure-Vision Closed-Loop Harness v3 Execution Engine.

Architecture grounded in 2026 GUI agent literature:
  1. AgentProg + Self-GC (2026): Program-guided BeliefState & (dhash, uv) TransitionMemory.
  2. Evidence-First Reflection (EFR, Aug 2026) + VisCritic (Jun 2026): Action-induced multi-scale
     visual diff extraction & Before/After side-by-side evidence cards.
  3. RegionFocus (ICCV) + GTA1 (ICLR): Coarse-to-Fine 2x visual zoom grounding on retry / miss.
  4. LoopRoute + WM-IncPRM + LGWM (Oct-Nov 2026) + BacktrackAgent + PreFlect:
     - System 1 fast path: belief-based pre-check pruning + zero-VLM fast missed-tap retry.
     - System 2 recovery path: transition-consistency guard, zoom-replan, and visual-hash backtrack.

Strict pure-vision isolation:
  `VisualHarnessV3` NEVER receives `JudgeChannel`. Ground truth scoring is performed externally.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from device import ChromiumBrowserDevice, Device, JudgeChannel, PerturbedDeviceWrapper
from mai_client import MaiVlmClient, NormalizedAction
from runner import _dispatch, _page_redirect_prompt, annotate_action
from subgoals import SubgoalSpec
from v3_belief_planner import BeliefState, TransitionRecord, compile_v3_program_dynamic
from v3_visual_diff import (
    VisualDiffEvidence,
    build_efr_diff_card,
    compute_dhash,
    denoised_roi_diff_l1,
    extract_visual_diff,
    hamming_hex,
)
from v3_zoom_grounder import CoarseToFineZoomGrounder
from verifier import (
    ROI_CALL_HANGUP,
    ROI_PHONE_PNUM,
    VerificationResult,
    VisualVerifier,
    crop_zoom_pil,
    roi_diff_l1,
)

# Passenger/Driver temperature stepper ROIs (strictly screen-coordinate visual crops)
ROI_TEMP_TL = (0.18, 0.06, 0.34, 0.38)
ROI_TEMP_TR = (0.84, 0.06, 0.99, 0.38)

_SPECIALIZED_PRECHECK_KEYS = frozenset({
    "music_play",
    "seat_heat",
    "climate_power",
    "climate_temp",
    "wheel_heat",
    "bright_auto",
    "bright_value",
    "phone_keypad_ready",
    "phone_calling",
    "efr_hide_call",
    "weather_app",
    "nav_stage",
    "nav_opt",
})

_IDEMPOTENT_EFR_KEYS = frozenset({
    "efr_nav_tab",
    "efr_option_seg",
    "efr_toggle_seg",
})


def _red_hangup_frac(image: Image.Image) -> float:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    x1 = max(0, int(round(ROI_CALL_HANGUP[0] * w)))
    y1 = max(0, int(round(ROI_CALL_HANGUP[1] * h)))
    x2 = min(w, int(round(ROI_CALL_HANGUP[2] * w)))
    y2 = min(h, int(round(ROI_CALL_HANGUP[3] * h)))
    patch = arr[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0
    r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
    return float(((r > 155.0) & ((r - g) > 55.0) & ((r - b) > 55.0)).mean())


class VisualHarnessV3:
    """Pure-vision closed-loop Harness v3 controller."""

    def __init__(
        self,
        device: Device,
        vlm: MaiVlmClient,
        *,
        max_steps: int = 18,
        planner_mode: str = "hybrid",
        out_dir: Path | None = None,
        on_after_step: Callable[[int, int], None] | None = None,
    ) -> None:
        self.device = device
        self.vlm = vlm
        self.verifier = VisualVerifier(vlm)
        self.zoom_grounder = CoarseToFineZoomGrounder(vlm)
        self.max_steps = max_steps
        self.planner_mode = planner_mode
        self.out_dir = out_dir
        self.on_after_step = on_after_step
        self.planner_used = planner_mode

        self.step_idx = 0
        self.dispatched_actions = 0
        self.policy_queries = 0
        self.verifier_queries = 0
        self.retries = 0
        self.steps_log: list[dict[str, Any]] = []
        self.belief: BeliefState | None = None

        if self.out_dir is not None:
            (self.out_dir / "frames").mkdir(parents=True, exist_ok=True)

    def _save_frame(self, img: Image.Image, name: str) -> str:
        if self.out_dir is None:
            return ""
        rel = f"frames/{name}"
        img.save(self.out_dir / rel)
        return rel

    def _emit_step(self, rec: dict[str, Any], sg_idx: int) -> None:
        self.steps_log.append(rec)
        if self.out_dir is not None:
            with (self.out_dir / "steps.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if self.on_after_step is not None:
            self.on_after_step(self.step_idx, sg_idx)

    def _verify_specialized_or_temp(self, image: Image.Image, sg: SubgoalSpec) -> VerificationResult:
        """Specialized verifier with targeted ROI cropping for passenger/driver temperature & hide-call."""
        if sg.verifier_key == "efr_hide_call":
            rf = _red_hangup_frac(image)
            roi = crop_zoom_pil(image, ROI_CALL_HANGUP, zoom=1.8)
            if rf < 0.08:
                return VerificationResult(
                    status="achieved",
                    observed_page="phone",
                    observed_value="hidden",
                    evidence=f"左侧通话卡片已隐藏（红色挂断按钮已消失，红像素占比 {rf:.2f}）",
                    region_uv=ROI_CALL_HANGUP,
                    latency_s=0.01,
                    roi_image=roi,
                )
            return VerificationResult(
                status="not_achieved",
                observed_page="phone",
                observed_value="visible",
                evidence=f"左侧通话卡片仍显示（红像素占比 {rf:.2f}）",
                region_uv=ROI_CALL_HANGUP,
                latency_s=0.01,
                roi_image=roi,
            )

        if sg.verifier_key == "climate_temp" and sg.verifier_args.get("side") == "tR":
            # Zoom exclusively onto the passenger temperature stepper ROI on the far right
            # so the VLM never confuses driver temperature (left) with passenger temperature (right).
            target = float(sg.verifier_args["target"])
            roi_img = crop_zoom_pil(image, ROI_TEMP_TR, zoom=2.2)
            parsed, raw, dt = self.vlm.verify_image(
                roi_img,
                f"核验目标：图中副驾温度当前是否为 {target:.1f} 度？请准确读出显示的温度数字。",
            )
            res = VerificationResult(
                status=parsed["status"],
                observed_page="climate",
                observed_value=parsed["observed_value"],
                evidence=parsed["evidence"],
                region_uv=ROI_TEMP_TR,
                latency_s=dt,
                raw_output=raw,
                roi_image=roi_img,
            )
            m = re.search(r"(\d{2}(?:\.\d)?)", res.evidence or res.observed_value or "")
            if m:
                try:
                    obs_t = float(m.group(1))
                    res.observed_value = f"{obs_t:.1f}"
                    res.status = "achieved" if abs(obs_t - target) < 0.05 else "not_achieved"
                except ValueError:
                    pass
            return res

        return self.verifier.verify_subgoal(image, sg)

    def _should_run_precheck(self, sg: SubgoalSpec, attempt: int, belief: BeliefState) -> bool:
        """System 1 Adaptive Pre-Check Pruning (LoopRoute / Efficient GUI Agents)."""
        k = sg.verifier_key
        # Always pre-check idempotent terminal states on attempt 1 (preserves 0-click idempotence!)
        if k in _SPECIALIZED_PRECHECK_KEYS:
            return True
        # For root page_check: prune if BeliefState ALREADY knows we are on a DIFFERENT page!
        if k == "page_check":
            tgt = sg.verifier_args.get("target_page", "")
            if attempt == 1 and belief.current_page not in ("unknown", tgt):
                belief.total_pruned_prechecks += 1
                return False
            return True
        # For phone_digits: skip pre-check after keypad_ready / previous digit was just verified!
        if k == "phone_digits":
            if attempt == 1 and belief.confirmed_facts.get("phone_keypad") == "ready":
                belief.total_pruned_prechecks += 1
                return False
            return True
        # For general EFR milestones (nav tabs, segmented options, toggles, direct actions):
        # System 1 skips full-screen VLM pre-check and verifies via EFR transition evidence post-action!
        belief.total_pruned_prechecks += 1
        return False

    def _evaluate_efr_transition(
        self,
        sg: SubgoalSpec,
        before: Image.Image,
        after: Image.Image,
        click_uv: tuple[float, float] | None,
        ev: VisualDiffEvidence,
        belief: BeliefState,
    ) -> tuple[str, VerificationResult]:
        """System 2 EFR + LGWM Transition Critic for general/unseen controls.

        Returns (decision, VerificationResult) where decision in {'KEEP', 'ZOOM_REPLAN', 'BACKTRACK'}.
        """
        k = sg.verifier_key
        a = sg.verifier_args
        diff_card = build_efr_diff_card(before, after, click_uv, ev)

        # 1. LGWM Unintended Full-Page Exit Guard
        expect_theme = bool(a.get("expect_theme_change", False))
        if ev.transition_class == "full_page_or_theme" and not expect_theme and k in (
            "efr_nav_tab", "efr_option_seg", "efr_toggle_seg", "efr_toggle_btn", "efr_action_change"
        ):
            # Verify whether we accidentally jumped off the expected page!
            if sg.expected_page and sg.expected_page not in ("any_with_media", None):
                pg_sg = SubgoalSpec(
                    subgoal_id="lgwm_page_guard",
                    clause="检查当前页面",
                    goal_type="open_page_or_app",
                    action_prompt="",
                    expected_page=sg.expected_page,
                    target_entity=sg.expected_page,
                    desired_value=sg.expected_page,
                    verifier_key="page_check",
                    verifier_args={"target_page": sg.expected_page},
                )
                pg_res = self.verifier.verify_subgoal(after, pg_sg)
                self.verifier_queries += 1
                belief.observe_frame(ev.after_dhash, pg_res.observed_page)
                if pg_res.status != "achieved" and pg_res.observed_page not in ("unknown", sg.expected_page):
                    belief.add_reflection(
                        f"上次操作引发异常全屏跳转至 {pg_res.observed_page} 页，已触发回溯返回 {sg.expected_page} 页。"
                    )
                    return "BACKTRACK", VerificationResult(
                        status="not_achieved",
                        observed_page=pg_res.observed_page,
                        observed_value="wrong_page_transition",
                        evidence=f"LGWM 转移守卫检测到异常跳转至 {pg_res.observed_page} 页（globalDiff={ev.global_diff_l1:.1f}）",
                        region_uv=(0.0, 0.0, 1.0, 1.0),
                        latency_s=pg_res.latency_s,
                        roi_image=diff_card,
                    )

        # 2. Transition signature match per general UI primitive (noise-floor-calibrated excess scale)
        if k == "efr_nav_tab":
            if ev.right_pane_diff_l1 >= 0.8 or ev.local_click_diff_l1 >= 0.5 or ev.global_diff_l1 >= 0.4:
                belief.record_fact(f"tab:{sg.target_entity}", sg.desired_value)
                return "KEEP", VerificationResult(
                    status="achieved",
                    observed_page=sg.expected_page or belief.current_page,
                    observed_value=sg.desired_value,
                    evidence=f"EFR 视觉转移确认标签切换（rightDiff={ev.right_pane_diff_l1:.2f}, localDiff={ev.local_click_diff_l1:.2f}）",
                    region_uv=ev.changed_bbox_uv or (0.0, 0.0, 1.0, 1.0),
                    latency_s=0.01,
                    roi_image=diff_card,
                )
            return "ZOOM_REPLAN", VerificationResult(
                status="not_achieved",
                observed_page=belief.current_page,
                observed_value="weak_tab_diff",
                evidence=f"EFR 未检测到有效面板切换（rightDiff={ev.right_pane_diff_l1:.2f}, localDiff={ev.local_click_diff_l1:.2f}）",
                region_uv=(0.0, 0.0, 1.0, 1.0),
                latency_s=0.01,
                roi_image=diff_card,
            )

        if k in ("efr_option_seg", "efr_toggle_seg"):
            if expect_theme and ev.global_diff_l1 >= 8.0:
                belief.record_fact(sg.target_entity, sg.desired_value)
                return "KEEP", VerificationResult(
                    status="achieved",
                    observed_page=sg.expected_page or belief.current_page,
                    observed_value=sg.desired_value,
                    evidence=f"EFR 视觉转移确认主题切换（globalDiff={ev.global_diff_l1:.1f}）",
                    region_uv=(0.0, 0.0, 1.0, 1.0),
                    latency_s=0.01,
                    roi_image=diff_card,
                )
            if ev.local_click_diff_l1 >= 0.40 or ev.global_diff_l1 >= 0.25:
                belief.record_fact(sg.target_entity, sg.desired_value)
                return "KEEP", VerificationResult(
                    status="achieved",
                    observed_page=sg.expected_page or belief.current_page,
                    observed_value=sg.desired_value,
                    evidence=f"EFR 视觉转移确认分段选项高亮变化（localDiff={ev.local_click_diff_l1:.2f}, globalDiff={ev.global_diff_l1:.2f}）",
                    region_uv=ev.changed_bbox_uv or (0.0, 0.0, 1.0, 1.0),
                    latency_s=0.01,
                    roi_image=diff_card,
                )
            return "ZOOM_REPLAN", VerificationResult(
                status="not_achieved",
                observed_page=belief.current_page,
                observed_value="weak_option_diff",
                evidence=f"EFR 未检测到选项区域变化（localDiff={ev.local_click_diff_l1:.2f}）",
                region_uv=(0.0, 0.0, 1.0, 1.0),
                latency_s=0.01,
                roi_image=diff_card,
            )

        # efr_toggle_btn / efr_action_change
        region_req = a.get("expect_region", "any")
        region_ok = True
        if region_req == "left":
            region_ok = (ev.left_pane_diff_l1 >= 0.35) or (ev.local_click_diff_l1 >= 0.40)
        elif region_req == "right":
            region_ok = (ev.right_pane_diff_l1 >= 0.40) or (ev.local_click_diff_l1 >= 0.40)

        if region_ok and (ev.local_click_diff_l1 >= 0.40 or ev.global_diff_l1 >= 0.25):
            belief.record_fact(sg.target_entity, sg.desired_value)
            return "KEEP", VerificationResult(
                status="achieved",
                observed_page=sg.expected_page or belief.current_page,
                observed_value=sg.desired_value,
                evidence=f"EFR 视觉转移确认动作生效（localDiff={ev.local_click_diff_l1:.2f}, globalDiff={ev.global_diff_l1:.2f}）",
                region_uv=ev.changed_bbox_uv or (0.0, 0.0, 1.0, 1.0),
                latency_s=0.01,
                roi_image=diff_card,
            )

        return "ZOOM_REPLAN", VerificationResult(
            status="not_achieved",
            observed_page=belief.current_page,
            observed_value="weak_action_diff",
            evidence=f"EFR 动作未在预期区域产生有效变化（localDiff={ev.local_click_diff_l1:.2f}, left={ev.left_pane_diff_l1:.2f}, right={ev.right_pane_diff_l1:.2f}）",
            region_uv=(0.0, 0.0, 1.0, 1.0),
            latency_s=0.01,
            roi_image=diff_card,
        )

    def _run_backtrack(self, target_page: str, sg_i: int, belief: BeliefState) -> bool:
        """BacktrackAgent-style explicit recovery action to return to expected root page."""
        redir = _page_redirect_prompt(target_page)
        if not redir or self.step_idx >= self.max_steps:
            return False
        belief.total_backtracks += 1
        self.step_idx += 1
        before = self.device.screenshot()
        b_rel = self._save_frame(before, f"step_{self.step_idx:02d}_bt_before.png")
        act = self.vlm.predict_action(before, redir, hint_text=f"回溯恢复：请立即返回 {target_page} 页面")
        self.policy_queries += 1
        dispatched = False
        after_rel = ""
        if act.kind in ("click", "long_press", "swipe", "back", "home"):
            _dispatch(self.device, act)
            self.dispatched_actions += 1
            dispatched = True
            after = self.device.screenshot()
            after_rel = self._save_frame(after, f"step_{self.step_idx:02d}_bt_after.png")
            belief.observe_frame(compute_dhash(after), target_page)
        self._emit_step({
            "step_idx": self.step_idx,
            "subgoal_id": f"backtrack_to_{target_page}",
            "subgoal_clause": f"回溯返回{target_page}",
            "attempt_idx": 1,
            "before_image": b_rel,
            "after_image": after_rel,
            "annotated_image": "",
            "roi_images": [],
            "pre_check": {"ran": False},
            "policy_call": {"prompt": redir, "kind": act.kind, "uv": [round(x, 4) for x in act.uv] if act.uv else None},
            "execution": {"dispatched": dispatched, "skip_reason": ""},
            "post_check": {"ran": False, "decision": "backtrack_executed"},
        }, sg_i)
        return dispatched

    def _execute_milestone(self, sg_i: int, sg: SubgoalSpec, belief: BeliefState) -> tuple[bool, str]:
        last_slider_uv: tuple[float, float] | None = None
        last_slider_obs: int | None = None
        use_zoom_next = False
        last_coarse_uv: tuple[float, float] | None = None
        last_temp_obs: float | None = None
        no_change_streak = 0

        for attempt in range(1, sg.max_attempts + 1):
            if self.step_idx >= self.max_steps:
                return False, f"budget_exhausted_at_{sg.subgoal_id}"

            self.step_idx += 1
            before = self.device.screenshot()
            b_dhash = compute_dhash(before)
            belief.observe_frame(b_dhash)
            b_rel = self._save_frame(before, f"step_{self.step_idx:02d}_before.png")
            roi_files: list[str] = []

            # 1. System 1/2 Adaptive Pre-Check
            pre: VerificationResult | None = None
            if self._should_run_precheck(sg, attempt, belief):
                pre = self._verify_specialized_or_temp(before, sg)
                self.verifier_queries += 1
                belief.observe_frame(b_dhash, pre.observed_page)
                if pre.roi_image is not None:
                    roi_files.append(self._save_frame(pre.roi_image, f"step_{self.step_idx:02d}_pre_roi.png"))
                if pre.status == "unknown":
                    time.sleep(0.2)
                    before2 = self.device.screenshot()
                    pre2 = self._verify_specialized_or_temp(before2, sg)
                    self.verifier_queries += 1
                    if pre2.status != "unknown":
                        pre = pre2
                        before = before2

            rec: dict[str, Any] = {
                "step_idx": self.step_idx,
                "subgoal_id": sg.subgoal_id,
                "subgoal_clause": sg.clause,
                "attempt_idx": attempt,
                "before_image": b_rel,
                "after_image": "",
                "annotated_image": "",
                "roi_images": roi_files,
                "pre_check": ({"ran": True, **pre.to_log_dict()} if pre is not None else {"ran": False, "pruned_by_belief": True}),
                "policy_call": None,
                "execution": {"dispatched": False, "skip_reason": "", "device_latency_s": 0.0, "fast_retries": 0},
                "post_check": {"ran": False},
            }

            if pre is not None and pre.status == "achieved":
                belief.record_fact(sg.target_entity, sg.desired_value)
                if sg.verifier_key == "page_check":
                    belief.current_page = sg.verifier_args["target_page"]
                if sg.verifier_key == "phone_keypad_ready":
                    belief.record_fact("phone_keypad", "ready")
                rec["execution"]["skip_reason"] = "already_achieved_pre_check"
                self._emit_step(rec, sg_i)
                return True, ""

            # 2. Construct prompt + PreFlect hints + dynamic direction / page redirection
            prompt = sg.action_prompt
            hint = sg.nav_hint
            blocked = belief.blocked_for_current_screen()

            if sg.verifier_key == "climate_temp":
                obs_str = (pre.observed_value if pre and pre.observed_value else "") or (
                    f"{last_temp_obs:.1f}" if last_temp_obs is not None else ""
                )
                if obs_str:
                    try:
                        cur_t = float(obs_str)
                        tgt_t = float(sg.verifier_args["target"])
                        side_cn = sg.verifier_args["side_cn"]
                        if cur_t > tgt_t + 0.05:
                            prompt = f"点击{side_cn}温度的调低按钮"
                        elif cur_t < tgt_t - 0.05:
                            prompt = f"点击{side_cn}温度的调高按钮"
                    except ValueError:
                        pass

            # Wrong-page redirection based on observed page
            obs_pg = pre.observed_page if pre is not None else belief.current_page
            if sg.expected_page and obs_pg not in ("unknown", sg.expected_page):
                if sg.expected_page == "any_with_media" and obs_pg == "climate":
                    prompt = "点击“桌面”按钮"
                    hint = "当前在空调全屏页看不到音乐控件，先返回桌面再操作音乐"
                elif sg.expected_page in ("climate", "apps", "settings", "phone", "nav", "music", "home") and sg.verifier_key != "page_check":
                    redir = _page_redirect_prompt(sg.expected_page)
                    if redir:
                        prompt = redir
                        hint = f"当前在 {obs_pg} 页，请先进入目标页面 {sg.expected_page}"

            if blocked:
                b_txt = ", ".join(f"[{int(u*1000)}, {int(v*1000)}]" for u, v in blocked)
                hint = (hint + "；" if hint else "") + f"坐标 {b_txt} 附近已验证无效，请改点其他有效入口。"
            if attempt > 1 and belief.reflection_notes:
                hint = (hint + "；" if hint else "") + belief.reflection_notes[-1]

            # 3. Action Selection: 1D Visual Servoing | System 2 Zoom Grounding | System 1 Full Grounding
            act: NormalizedAction | None = None
            zoom_meta: dict[str, Any] = {"zoom_used": False}

            if (
                sg.verifier_key == "bright_value"
                and last_slider_uv is not None
                and last_slider_obs is not None
                and pre is not None
                and pre.observed_value.isdigit()
            ):
                cur_b = int(pre.observed_value)
                tgt_b = int(sg.verifier_args["target"])
                tol_b = int(sg.verifier_args.get("tol", 6))
                if abs(cur_b - tgt_b) > tol_b:
                    du = max(-0.08, min(0.08, (tgt_b - cur_b) * 0.0028))
                    if abs(du) < 0.008:
                        du = -0.012 if cur_b > tgt_b else 0.012
                    u_next = max(0.56, min(0.85, last_slider_uv[0] + du))
                    v_next = last_slider_uv[1]
                    act = NormalizedAction(
                        kind="click",
                        uv=(u_next, v_next),
                        raw_output=f"<v3_visual_servo cur={cur_b} target={tgt_b} u={u_next:.4f} v={v_next:.4f}>",
                        latency_s=0.0,
                        parse_attempts=1,
                    )

            if act is None and use_zoom_next and last_coarse_uv is not None:
                act, zoom_meta = self.zoom_grounder.ground_zoom_refined(
                    before, prompt, last_coarse_uv, hint_text=hint, blocked_regions=blocked
                )
                self.policy_queries += 1
                belief.total_zoom_groundings += 1
                use_zoom_next = False

            if act is None:
                act = self.vlm.predict_action(before, prompt, hint_text=hint)
                self.policy_queries += 1
                if act.uv is not None:
                    last_coarse_uv = act.uv

            rec["policy_call"] = {
                "prompt": prompt,
                "hint": hint,
                "raw_output": act.raw_output,
                "kind": act.kind,
                "uv": [round(x, 4) for x in act.uv] if act.uv else None,
                "latency_s": act.latency_s,
                "parse_attempts": act.parse_attempts,
                **zoom_meta,
            }

            if act.kind in ("invalid", "terminate"):
                rec["execution"]["skip_reason"] = f"policy_{act.kind}"
                self._emit_step(rec, sg_i)
                if attempt < sg.max_attempts:
                    self.retries += 1
                    continue
                return False, f"policy_{act.kind}_at_{sg.subgoal_id}"

            # 4. Execute Action + System 1 Zero-VLM Fast Missed-Tap Retry!
            anno = annotate_action(before, act, blocked)
            rec["annotated_image"] = self._save_frame(anno, f"step_{self.step_idx:02d}_anno.png")
            dev_s = _dispatch(self.device, act)
            self.dispatched_actions += 1
            after = self.device.screenshot()
            ev = extract_visual_diff(before, after, act.uv)

            def _is_zero_effect(cur_ev: VisualDiffEvidence, cur_after: Image.Image) -> bool:
                if sg.verifier_key == "phone_digits":
                    return denoised_roi_diff_l1(before, cur_after, ROI_PHONE_PNUM) < 0.12
                return cur_ev.transition_class == "no_change"

            fast_retries_here = 0
            # Up to 2 zero-VLM fast retries on exact same coord when NO visual change occurs!
            # Safety guard: NEVER blind-fast-retry cyclic_level controls (e.g. 0->3->2->1->0 seat heat),
            # because tiny badge digit changes (3->2) could overshoot if retried before zoomed ROI verification!
            while (
                sg.goal_type != "cyclic_level"
                and _is_zero_effect(ev, after)
                and fast_retries_here < 2
                and self.dispatched_actions < self.max_steps + 6
            ):
                fast_retries_here += 1
                belief.total_fast_retries += 1
                self.retries += 1
                dev_s += _dispatch(self.device, act)
                self.dispatched_actions += 1
                after = self.device.screenshot()
                ev = extract_visual_diff(before, after, act.uv)

            rec["after_image"] = self._save_frame(after, f"step_{self.step_idx:02d}_after.png")
            rec["execution"] = {
                "dispatched": True,
                "skip_reason": "",
                "device_latency_s": round(dev_s, 3),
                "fast_retries": fast_retries_here,
            }
            belief.observe_frame(ev.after_dhash)

            # 5. Handle Persistent Zero-Effect After Fast Retries (skip for cyclic_level -> always verify zoomed ROI)
            if sg.goal_type != "cyclic_level" and _is_zero_effect(ev, after):
                # For idempotent settings tabs / segmented pills already on the verified target page,
                # 3 consecutive zero-diff clicks at the exact VLM target means the item is ALREADY selected!
                if sg.verifier_key in _IDEMPOTENT_EFR_KEYS and (
                    sg.expected_page is None or belief.current_page in (sg.expected_page, "unknown")
                ):
                    belief.record_fact(sg.target_entity, sg.desired_value)
                    rec["post_check"] = {
                        "ran": True,
                        "status": "achieved",
                        "decision": "idempotent_already_selected",
                        "evidence": "连续点击目标标签/分段选项均无视觉变化，判定目标已处于选中状态（幂等通过）",
                        "visual_diff": ev.to_dict(),
                    }
                    self._emit_step(rec, sg_i)
                    return True, ""

                # Otherwise genuine decoy / dead area (e.g., home weather card!) -> Blacklist + Zoom/Replan!
                no_change_streak += 1
                if act.uv is not None:
                    belief.record_transition(TransitionRecord(
                        dhash=b_dhash, uv=act.uv, transition_class=ev.transition_class,
                        local_diff_l1=ev.local_click_diff_l1, global_diff_l1=ev.global_diff_l1,
                        outcome="blacklisted",
                    ))
                    belief.add_reflection(
                        f"坐标 [{int(act.uv[0]*1000)}, {int(act.uv[1]*1000)}] 多次点击无视觉响应，疑似不可交互假入口，请换其他入口或放大重定位。"
                    )
                use_zoom_next = (no_change_streak == 1)
                rec["post_check"] = {
                    "ran": True,
                    "status": "not_achieved",
                    "decision": "blacklist_and_zoom_replan",
                    "evidence": "多次点击均无视觉变化，已加入黑名单并触发重规划",
                    "visual_diff": ev.to_dict(),
                }
                self._emit_step(rec, sg_i)
                continue

            no_change_streak = 0

            # 6. Post-Action Verification: Specialized Domain vs General EFR Transition Critic
            if sg.verifier_key.startswith("efr_") and sg.verifier_key != "efr_hide_call":
                decision, post = self._evaluate_efr_transition(sg, before, after, act.uv, ev, belief)
                if post.roi_image is not None:
                    roi_files.append(self._save_frame(post.roi_image, f"step_{self.step_idx:02d}_efr_card.png"))
                rec["post_check"] = {
                    "ran": True,
                    "decision": decision,
                    "visual_diff": ev.to_dict(),
                    **post.to_log_dict(),
                }
                self._emit_step(rec, sg_i)
                if decision == "KEEP":
                    return True, ""
                if decision == "BACKTRACK" and sg.expected_page:
                    self._run_backtrack(sg.expected_page, sg_i, belief)
                    self.retries += 1
                    continue
                use_zoom_next = True
                self.retries += 1
                continue

            # Specialized high-precision verifier path (F01-F12 + temp + phone + nav + hide_call)
            post = self._verify_specialized_or_temp(after, sg)
            if sg.verifier_key not in ("phone_calling", "efr_hide_call"):
                self.verifier_queries += 1
            belief.observe_frame(ev.after_dhash, post.observed_page)
            if post.roi_image is not None:
                roi_files.append(self._save_frame(post.roi_image, f"step_{self.step_idx:02d}_post_roi.png"))

            # Track brightness visual servo state
            if sg.verifier_key == "bright_value" and act.uv and ev.global_diff_l1 >= 0.4 and post.observed_value.isdigit():
                last_slider_uv = act.uv
                last_slider_obs = int(post.observed_value)

            # Track temperature reading for next stepper direction
            if sg.verifier_key == "climate_temp" and post.observed_value:
                try:
                    last_temp_obs = float(post.observed_value)
                except ValueError:
                    pass

            # Repeating-digit safeguard for dialpad (e.g., 4000 -> 40000) using denoised ROI_PHONE_PNUM diff
            if sg.verifier_key == "phone_digits":
                pnum_diff = denoised_roi_diff_l1(before, after, ROI_PHONE_PNUM)
                pref = sg.verifier_args.get("expected_prefix", "")
                if post.status == "achieved" and pnum_diff < 0.12:
                    post.status = "not_achieved"
                    post.evidence = f"{post.evidence} (去噪号码栏差分={pnum_diff:.2f}，疑似漏点)"
                elif (
                    post.status == "not_achieved"
                    and pnum_diff >= 0.30
                    and len(pref) >= 5
                    and pref[-4:] == pref[-1] * 4
                ):
                    post.status = "achieved"
                    post.evidence = f"{post.evidence} (去噪号码栏差分={pnum_diff:.2f}，确认追加重复位 {pref[-1]} -> {pref})"

            if post.status == "achieved":
                belief.record_fact(sg.target_entity, sg.desired_value)
                if sg.verifier_key == "page_check":
                    belief.current_page = sg.verifier_args["target_page"]
                if sg.verifier_key == "phone_keypad_ready":
                    belief.record_fact("phone_keypad", "ready")
                rec["post_check"] = {
                    "ran": True,
                    "decision": "KEEP",
                    "visual_diff": ev.to_dict(),
                    **post.to_log_dict(),
                }
                self._emit_step(rec, sg_i)
                return True, ""

            # Not yet achieved -> decide CONTINUE vs ZOOM_REPLAN vs BACKTRACK
            if sg.goal_type in ("cyclic_level", "stepper_or_slider"):
                decision = "continue_cyclic_or_stepper"
            else:
                self.retries += 1
                if belief.stagnation_count_for_current(hamming_hex) >= 3 and sg.expected_page and sg.expected_page not in ("any_with_media", None):
                    decision = "BACKTRACK"
                else:
                    decision = "ZOOM_REPLAN"
                    use_zoom_next = True

            rec["post_check"] = {
                "ran": True,
                "decision": decision,
                "visual_diff": ev.to_dict(),
                **post.to_log_dict(),
            }
            self._emit_step(rec, sg_i)
            if decision == "BACKTRACK" and sg.expected_page:
                self._run_backtrack(sg.expected_page, sg_i, belief)

        return False, f"max_attempts_exhausted:{sg.subgoal_id}"

    def run(self, instruction: str) -> dict[str, Any]:
        t0 = time.monotonic()
        belief = BeliefState(instruction=instruction)
        self.belief = belief
        init_img = self.device.screenshot() if self.planner_mode in ("vlm", "hybrid") else None
        subgoals, self.planner_used = compile_v3_program_dynamic(
            instruction,
            planner_mode=self.planner_mode,
            vlm=self.vlm,
            image=init_img,
        )

        for sg_i, sg in enumerate(subgoals):
            ok, fail_reason = self._execute_milestone(sg_i, sg, belief)
            if not ok:
                status = "max_steps" if "budget" in fail_reason else "failure"
                return self._finish(status, fail_reason, t0, belief)

        # End-of-Task Hold Check for persistent music state if observable
        cur_img = self.device.screenshot()
        for sg_i, sg in enumerate(subgoals):
            if sg.must_hold_at_end and sg.verifier_key == "music_play":
                res = self.verifier.verify_subgoal(cur_img, sg)
                self.verifier_queries += 1
                if res.observed_page != "climate" and res.status == "not_achieved":
                    if self.step_idx < self.max_steps:
                        ok, fail_reason = self._execute_milestone(sg_i, sg, belief)
                        if not ok:
                            return self._finish("failure", f"hold_check_failed:{fail_reason}", t0, belief)
                    else:
                        return self._finish("failure", f"hold_check_failed:{sg.subgoal_id}", t0, belief)

        return self._finish("success", "all_milestones_verified_v3", t0, belief)

    def _finish(self, status: str, reason: str, t0: float, belief: BeliefState) -> dict[str, Any]:
        return {
            "group": "V3",
            "agent_declared_status": status,
            "agent_reason": reason,
            "steps_logged": len(self.steps_log),
            "dispatched_actions": self.dispatched_actions,
            "policy_queries": self.policy_queries,
            "verifier_queries": self.verifier_queries,
            "retries": self.retries,
            "wall_time_s": round(time.monotonic() - t0, 3),
            "v3_telemetry": {**belief.to_summary_dict(), "planner_mode": self.planner_mode, "planner_used": self.planner_used},
        }


def run_v3_episode_with_judge(
    *,
    html_path: str | Path,
    vlm: MaiVlmClient,
    case: dict[str, Any],
    perturbation_name: str,
    out_dir: Path,
    planner_mode: str = "hybrid",
) -> dict[str, Any]:
    """Run one isolated Harness v3 episode with external JudgeChannel scoring."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("steps.jsonl", "judge_trace.jsonl"):
        p = out_dir / fn
        if p.exists():
            p.unlink()

    if perturbation_name == "camera_drop15":
        pert_cfg: dict[str, Any] = {"camera_degrade": True, "drop_clicks": [], "drop_prob": 0.15}
    elif perturbation_name == "drop15":
        pert_cfg = {"camera_degrade": False, "drop_clicks": [], "drop_prob": 0.15}
    else:
        pert_cfg = case["perturbations"].get(perturbation_name, {"camera_degrade": False, "drop_clicks": []})

    img_cond = "camera" if pert_cfg.get("camera_degrade", False) else "clean"
    case_seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(case["case_id"])) % 10000

    browser_dev = ChromiumBrowserDevice(html_path, image_condition=img_cond, camera_seed=case_seed)
    wrapper = PerturbedDeviceWrapper(
        browser_dev,
        drop_clicks=list(pert_cfg.get("drop_clicks", [])),
        drop_prob=float(pert_cfg.get("drop_prob", 0.0)),
        drop_seed=case_seed + 42,
    )
    judge = JudgeChannel(browser_dev, wrapper)

    try:
        initial_truth = judge.preset_state(case.get("initial_state_patch", {}))
        spec_meta = {
            "case_id": case["case_id"],
            "category": case["category"],
            "group": "V3",
            "perturbation": perturbation_name,
            "image_condition": img_cond,
            "perturbation_config": pert_cfg,
            "instruction": case["instruction"],
            "max_steps": case["max_steps"],
            "initial_state_patch": case.get("initial_state_patch", {}),
            "initial_truth_state": initial_truth,
        }
        (out_dir / "episode_spec.json").write_text(json.dumps(spec_meta, ensure_ascii=False, indent=2), encoding="utf-8")

        goal_expr = case["judge"]["goal_expr"]
        inv_expr = case["judge"]["invariant_expr"]
        reached_steps: list[int] = []

        def on_after_step(step_idx: int, sg_idx: int) -> None:
            wrapper.set_subgoal_index_for_judge(sg_idx)
            g_ok = judge.eval_bool(goal_expr)
            i_ok = judge.eval_bool(inv_expr)
            if g_ok:
                reached_steps.append(step_idx)
            jrow = {
                "step_idx": step_idx,
                "goal_satisfied": g_ok,
                "invariants_held": i_ok,
                "perturbation_events_so_far": len(judge.perturbation_events()),
                "truth_state": judge.snapshot_state(),
            }
            with (out_dir / "judge_trace.jsonl").open("a", encoding="utf-8") as jf:
                jf.write(json.dumps(jrow, ensure_ascii=False) + "\n")

        if judge.eval_bool(goal_expr):
            reached_steps.append(0)

        harness = VisualHarnessV3(
            wrapper,
            vlm,
            max_steps=int(case["max_steps"]),
            planner_mode=planner_mode,
            out_dir=out_dir,
            on_after_step=on_after_step,
        )
        run_info = harness.run(case["instruction"])

        final_truth = judge.snapshot_state()
        goal_end = judge.eval_bool(goal_expr)
        inv_end = judge.eval_bool(inv_expr)
        judge_success = bool(goal_end and inv_end)
        first_reached = reached_steps[0] if reached_steps else None
        goal_reversal = bool(first_reached is not None and not goal_end)
        false_completion = bool(run_info["agent_declared_status"] == "success" and not judge_success)
        pert_events = judge.perturbation_events()
        pert_recovered = (judge_success if len(pert_events) > 0 else None)

        failure_cat = None
        if not judge_success:
            if goal_reversal:
                failure_cat = "state_reversal"
            elif goal_end and not inv_end:
                failure_cat = "side_effect"
            elif len(pert_events) > 0 and not judge_success:
                failure_cat = "unrecovered_perturbation"
            elif false_completion:
                failure_cat = "misread_state"
            elif run_info["agent_declared_status"] == "max_steps":
                failure_cat = "step_budget_exhausted"
            else:
                failure_cat = "execution_or_entry_failure"

        result = {
            "case_id": case["case_id"],
            "category": case["category"],
            "group": "V3",
            "perturbation": perturbation_name,
            "instruction": case["instruction"],
            "agent_declared_status": run_info["agent_declared_status"],
            "agent_reason": run_info["agent_reason"],
            "judge_success": judge_success,
            "goal_satisfied_at_end": goal_end,
            "invariants_held": inv_end,
            "first_reached_step": first_reached,
            "goal_reversal_occurred": goal_reversal,
            "false_completion": false_completion,
            "perturbation_triggered_count": len(pert_events),
            "perturbation_events": pert_events,
            "perturbation_recovered": pert_recovered,
            "failure_category": failure_cat,
            "metrics": {
                "steps_logged": run_info["steps_logged"],
                "dispatched_actions": run_info["dispatched_actions"],
                "policy_queries": run_info["policy_queries"],
                "verifier_queries": run_info["verifier_queries"],
                "retries": run_info["retries"],
                "wall_time_s": run_info["wall_time_s"],
            },
            "v3_telemetry": run_info["v3_telemetry"],
            "final_page": final_truth.get("page"),
        }
        (out_dir / "episode_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
    finally:
        browser_dev.close()
