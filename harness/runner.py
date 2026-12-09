"""Unified Visual Harness Runner supporting controlled A / B / C / D ablation.

Groups:
  A: Open-loop native policy loop (full user instruction, no subgoals, no visual verifier).
  B: + Explicit SubgoalSpec planner & sequential tracker (no pre/post verification).
  C: + Pre-action check (idempotent skip) + Post-action visual verification + Final Hold Check.
  D: + Bounded Recovery (unknown re-observe, missed-tap retry, fake-entry region blacklist,
       wrong-page redirection).

Strict pure-vision isolation:
  `HarnessRunner` NEVER receives `JudgeChannel`. Ground-truth snapshots and scoring are
  performed externally by `run_episode_with_judge()`.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw

from device import ChromiumBrowserDevice, Device, JudgeChannel, PerturbedDeviceWrapper
from mai_client import MaiVlmClient, NormalizedAction
from subgoals import SubgoalSpec, compile_subgoals
from verifier import ROI_PHONE_PNUM, VerificationResult, VisualVerifier, frame_diff_l1, roi_diff_l1


def annotate_action(
    image: Image.Image,
    action: NormalizedAction,
    blocked: list[tuple[float, float]] | None = None,
) -> Image.Image:
    im = image.convert("RGB").copy()
    draw = ImageDraw.Draw(im)
    w, h = im.size
    if blocked:
        for bu, bv in blocked:
            cx, cy = bu * w, bv * h
            draw.rectangle((cx - 28, cy - 28, cx + 28, cy + 28), outline=(255, 165, 0), width=3)
    if action.uv:
        cx, cy = action.uv[0] * w, action.uv[1] * h
        r = 16
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 40, 40), width=4)
        draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=(255, 40, 40))
    if action.uv and action.uv2:
        x1, y1 = action.uv[0] * w, action.uv[1] * h
        x2, y2 = action.uv2[0] * w, action.uv2[1] * h
        draw.line((x1, y1, x2, y2), fill=(0, 180, 255), width=4)
    return im


def _dispatch(device: Device, action: NormalizedAction) -> float:
    t0 = time.monotonic()
    if action.kind == "click" and action.uv:
        device.click(action.uv[0], action.uv[1])
    elif action.kind == "long_press" and action.uv:
        device.long_press(action.uv[0], action.uv[1])
    elif action.kind == "swipe" and action.uv and action.uv2:
        device.swipe(action.uv[0], action.uv[1], action.uv2[0], action.uv2[1])
    elif action.kind == "back":
        device.back()
    elif action.kind == "home":
        device.home()
    return round(time.monotonic() - t0, 3)


def _page_redirect_prompt(expected_page: str) -> str | None:
    return {
        "climate": "点击“空调”按钮",
        "apps": "点击“应用中心”按钮",
        "home": "点击“桌面”按钮",
        "settings": "点击“车辆设置”按钮",
        "phone": "点击“电话”按钮",
        "nav": "点击“导航”按钮",
        "music": "点击“音乐”按钮",
        "any_with_media": "点击“桌面”按钮",
    }.get(expected_page)


class VisualHarness:
    def __init__(
        self,
        device: Device,
        vlm: MaiVlmClient,
        *,
        group: str = "D",
        max_steps: int = 12,
        out_dir: Path,
        on_after_step: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> None:
        assert group in ("A", "B", "C", "D")
        self.device = device
        self.vlm = vlm
        self.verifier = VisualVerifier(vlm)
        self.group = group
        self.max_steps = max_steps
        self.out_dir = out_dir
        self.frames_dir = out_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.on_after_step = on_after_step

        self.step_records: list[dict[str, Any]] = []
        self.dispatched_actions = 0
        self.policy_queries = 0
        self.verifier_queries = 0
        self.retries = 0
        self.step_idx = 0

    def _save_frame(self, image: Image.Image, name: str) -> str:
        rel = f"frames/{name}"
        image.save(self.out_dir / rel)
        return rel

    def _emit_step(self, rec: dict[str, Any], sg_idx: int) -> None:
        self.step_records.append(rec)
        with (self.out_dir / "steps.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if self.on_after_step:
            self.on_after_step(rec["step_idx"], sg_idx, rec)

    def run(self, instruction: str) -> dict[str, Any]:
        t0 = time.monotonic()
        init_img = self.device.screenshot()
        self._save_frame(init_img, "step_00_initial.png")

        if self.group == "A":
            status, reason = self._run_group_a(instruction)
        elif self.group == "B":
            status, reason = self._run_group_b(instruction)
        else:
            status, reason = self._run_group_cd(instruction, enable_recovery=(self.group == "D"))

        final_img = self.device.screenshot()
        self._save_frame(final_img, "final.png")
        return {
            "agent_declared_status": status,
            "agent_reason": reason,
            "steps_logged": self.step_idx,
            "dispatched_actions": self.dispatched_actions,
            "policy_queries": self.policy_queries,
            "verifier_queries": self.verifier_queries,
            "retries": self.retries,
            "wall_time_s": round(time.monotonic() - t0, 3),
        }

    # ---------- Group A: Pure Open-Loop Native Policy ----------
    def _run_group_a(self, instruction: str) -> tuple[str, str]:
        history: list[str] = []
        recent_clicks: list[tuple[float, float]] = []
        for _ in range(self.max_steps):
            self.step_idx += 1
            before = self.device.screenshot()
            b_rel = self._save_frame(before, f"step_{self.step_idx:02d}_before.png")
            hist_str = "\n".join(history[-6:])
            act = self.vlm.predict_action(before, instruction, history_text=hist_str)
            self.policy_queries += 1

            rec: dict[str, Any] = {
                "step_idx": self.step_idx,
                "subgoal_id": "open_loop",
                "subgoal_clause": instruction,
                "attempt_idx": self.step_idx,
                "before_image": b_rel,
                "after_image": "",
                "annotated_image": "",
                "roi_images": [],
                "pre_check": {"ran": False},
                "policy_call": {
                    "prompt": instruction,
                    "raw_output": act.raw_output,
                    "kind": act.kind,
                    "uv": [round(x, 4) for x in act.uv] if act.uv else None,
                    "latency_s": act.latency_s,
                    "parse_attempts": act.parse_attempts,
                },
                "execution": {"dispatched": False, "skip_reason": "", "device_latency_s": 0.0},
                "post_check": {"ran": False},
            }

            if act.kind == "terminate":
                self._emit_step(rec, 0)
                return act.status or "success", "model_terminate"
            if act.kind == "invalid":
                rec["execution"]["skip_reason"] = "parse_invalid"
                self._emit_step(rec, 0)
                return "failure", "parse_invalid"

            # Mild stuck guard matching original GuiAgent (3 identical clicks)
            if act.kind == "click" and act.uv:
                if len(recent_clicks) >= 2 and all(
                    math.hypot(act.uv[0] - x, act.uv[1] - y) < 0.015 for x, y in recent_clicks[-2:]
                ):
                    rec["execution"]["skip_reason"] = "stuck_same_coord_3x"
                    self._emit_step(rec, 0)
                    return "failure", "stuck_same_coord_3x"
                recent_clicks.append(act.uv)

            anno = annotate_action(before, act)
            rec["annotated_image"] = self._save_frame(anno, f"step_{self.step_idx:02d}_anno.png")
            dev_s = _dispatch(self.device, act)
            self.dispatched_actions += 1
            after = self.device.screenshot()
            rec["after_image"] = self._save_frame(after, f"step_{self.step_idx:02d}_after.png")
            rec["execution"] = {"dispatched": True, "skip_reason": "", "device_latency_s": dev_s}
            history.append(f"第{self.step_idx}步: {act.kind} {act.uv}")
            self._emit_step(rec, 0)

        return "max_steps", "step_budget_exhausted"

    # ---------- Group B: Explicit Subgoal Tracker (No Visual Verification) ----------
    def _run_group_b(self, instruction: str) -> tuple[str, str]:
        subgoals = compile_subgoals(instruction)
        for sg_i, sg in enumerate(subgoals):
            if self.step_idx >= self.max_steps:
                return "max_steps", f"budget_exhausted_at_{sg.subgoal_id}"
            self.step_idx += 1
            before = self.device.screenshot()
            b_rel = self._save_frame(before, f"step_{self.step_idx:02d}_before.png")
            act = self.vlm.predict_action(before, sg.action_prompt, hint_text=sg.nav_hint)
            self.policy_queries += 1

            rec: dict[str, Any] = {
                "step_idx": self.step_idx,
                "subgoal_id": sg.subgoal_id,
                "subgoal_clause": sg.clause,
                "attempt_idx": 1,
                "before_image": b_rel,
                "after_image": "",
                "annotated_image": "",
                "roi_images": [],
                "pre_check": {"ran": False},
                "policy_call": {
                    "prompt": sg.action_prompt,
                    "raw_output": act.raw_output,
                    "kind": act.kind,
                    "uv": [round(x, 4) for x in act.uv] if act.uv else None,
                    "latency_s": act.latency_s,
                    "parse_attempts": act.parse_attempts,
                },
                "execution": {"dispatched": False, "skip_reason": "", "device_latency_s": 0.0},
                "post_check": {"ran": False},
            }
            if act.kind in ("click", "long_press", "swipe", "back", "home"):
                anno = annotate_action(before, act)
                rec["annotated_image"] = self._save_frame(anno, f"step_{self.step_idx:02d}_anno.png")
                dev_s = _dispatch(self.device, act)
                self.dispatched_actions += 1
                after = self.device.screenshot()
                rec["after_image"] = self._save_frame(after, f"step_{self.step_idx:02d}_after.png")
                rec["execution"] = {"dispatched": True, "skip_reason": "", "device_latency_s": dev_s}
            self._emit_step(rec, sg_i)
        return "success", "all_subgoals_dispatched_blindly"

    # ---------- Groups C & D: Closed-Loop Visual Verification (+ Bounded Recovery in D) ----------
    def _run_group_cd(self, instruction: str, *, enable_recovery: bool) -> tuple[str, str]:
        subgoals = compile_subgoals(instruction)
        for sg_i, sg in enumerate(subgoals):
            ok, fail_reason = self._execute_subgoal_cd(sg_i, sg, enable_recovery=enable_recovery)
            if not ok:
                return ("max_steps" if "budget" in fail_reason else "failure"), fail_reason

        # End-of-Task Hold Check for persistent subgoals that are observable on the current screen
        cur_img = self.device.screenshot()
        for sg_i, sg in enumerate(subgoals):
            if not sg.must_hold_at_end:
                continue
            # Check persistent music state if we're not on climate full-screen
            if sg.verifier_key == "music_play":
                res = self.verifier.verify_subgoal(cur_img, sg)
                self.verifier_queries += 1
                if res.observed_page != "climate" and res.status == "not_achieved":
                    if enable_recovery and self.step_idx < self.max_steps:
                        ok, fail_reason = self._execute_subgoal_cd(sg_i, sg, enable_recovery=True)
                        if not ok:
                            return "failure", f"hold_check_recovery_failed:{fail_reason}"
                    else:
                        return "failure", f"hold_check_failed:{sg.subgoal_id}"

        return "success", "all_subgoals_verified"

    def _execute_subgoal_cd(self, sg_i: int, sg: SubgoalSpec, *, enable_recovery: bool) -> tuple[bool, str]:
        blocked_regions: list[tuple[float, float]] = []
        last_no_change_uv: tuple[float, float] | None = None
        no_change_streak = 0
        last_slider_uv: tuple[float, float] | None = None
        last_slider_obs: int | None = None

        for attempt in range(1, sg.max_attempts + 1):
            if self.step_idx >= self.max_steps:
                return False, f"budget_exhausted_at_{sg.subgoal_id}"

            self.step_idx += 1
            before = self.device.screenshot()
            b_rel = self._save_frame(before, f"step_{self.step_idx:02d}_before.png")
            roi_files: list[str] = []

            # 1. Pre-action visual verification (idempotence & state awareness)
            pre = self.verifier.verify_subgoal(before, sg)
            self.verifier_queries += 1
            if pre.roi_image is not None:
                roi_files.append(self._save_frame(pre.roi_image, f"step_{self.step_idx:02d}_pre_roi.png"))

            # Unknown handling in D: wait & re-capture once before acting on toggle/cyclic controls
            if enable_recovery and pre.status == "unknown":
                time.sleep(0.25)
                before2 = self.device.screenshot()
                pre2 = self.verifier.verify_subgoal(before2, sg)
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
                "pre_check": {"ran": True, **pre.to_log_dict()},
                "policy_call": None,
                "execution": {"dispatched": False, "skip_reason": "", "device_latency_s": 0.0},
                "post_check": {"ran": False},
            }

            if pre.status == "achieved":
                rec["execution"]["skip_reason"] = "already_achieved_pre_check"
                self._emit_step(rec, sg_i)
                return True, ""

            # 2. Decide action prompt (D can redirect if on wrong page or blacklist fake entry)
            prompt = sg.action_prompt
            hint = sg.nav_hint

            # Dynamic stepper direction adjustment for temperature based on verifier observed value!
            if sg.verifier_key == "climate_temp" and pre.observed_value:
                try:
                    cur_t = float(pre.observed_value)
                    tgt_t = float(sg.verifier_args["target"])
                    side_cn = sg.verifier_args["side_cn"]
                    if cur_t > tgt_t + 0.05:
                        prompt = f"点击“{side_cn}温度减”按钮"
                    elif cur_t < tgt_t - 0.05:
                        prompt = f"点击“{side_cn}温度加”按钮"
                except ValueError:
                    pass

            if enable_recovery:
                # Wrong-page redirection
                if sg.expected_page and pre.observed_page not in ("unknown", sg.expected_page):
                    if sg.expected_page == "any_with_media" and pre.observed_page == "climate":
                        prompt = "点击“桌面”按钮"
                        hint = "当前在空调全屏页看不到音乐控件，先返回桌面再操作音乐"
                    elif sg.expected_page in ("climate", "apps", "settings", "phone", "nav", "music", "home"):
                        redir = _page_redirect_prompt(sg.expected_page)
                        if redir and sg.verifier_key not in ("page_check",):
                            prompt = redir
                            hint = f"当前误在 {pre.observed_page} 页，请先进入目标页面 {sg.expected_page}"
                if blocked_regions:
                    b_txt = ", ".join(f"[{int(u*1000)}, {int(v*1000)}]" for u, v in blocked_regions)
                    hint = (hint + "；" if hint else "") + f"坐标 {b_txt} 附近已验证不可交互，请改点其他有效入口（如底栏应用中心）。"

            # Pure-vision 1D proportional visual servoing for brightness slider in Group D
            act: NormalizedAction | None = None
            if (
                enable_recovery
                and sg.verifier_key == "bright_value"
                and last_slider_uv is not None
                and last_slider_obs is not None
                and pre.observed_value.isdigit()
            ):
                cur_b = int(pre.observed_value)
                tgt_b = int(sg.verifier_args["target"])
                tol_b = int(sg.verifier_args.get("tol", 6))
                if abs(cur_b - tgt_b) > tol_b:
                    # Only apply proportional shift if the previous click was NOT a missed tap
                    du = max(-0.08, min(0.08, (tgt_b - cur_b) * 0.0028))
                    if abs(du) < 0.008:
                        du = -0.012 if cur_b > tgt_b else 0.012
                    u_next = max(0.56, min(0.85, last_slider_uv[0] + du))
                    v_next = last_slider_uv[1]
                    act = NormalizedAction(
                        kind="click",
                        uv=(u_next, v_next),
                        raw_output=f"<visual_servo cur={cur_b} target={tgt_b} u={u_next:.4f} v={v_next:.4f}>",
                        latency_s=0.0,
                        parse_attempts=1,
                    )

            if act is None:
                act = self.vlm.predict_action(before, prompt, hint_text=hint)
                self.policy_queries += 1
            rec["policy_call"] = {
                "prompt": prompt,
                "hint": hint,
                "raw_output": act.raw_output,
                "kind": act.kind,
                "uv": [round(x, 4) for x in act.uv] if act.uv else None,
                "latency_s": act.latency_s,
                "parse_attempts": act.parse_attempts,
            }

            if act.kind in ("invalid", "terminate"):
                rec["execution"]["skip_reason"] = f"policy_{act.kind}"
                self._emit_step(rec, sg_i)
                if enable_recovery and attempt < sg.max_attempts:
                    self.retries += 1
                    continue
                return False, f"policy_{act.kind}_at_{sg.subgoal_id}"

            # 3. Execute ONE physical action
            anno = annotate_action(before, act, blocked_regions)
            rec["annotated_image"] = self._save_frame(anno, f"step_{self.step_idx:02d}_anno.png")
            dev_s = _dispatch(self.device, act)
            self.dispatched_actions += 1
            after = self.device.screenshot()
            rec["after_image"] = self._save_frame(after, f"step_{self.step_idx:02d}_after.png")
            rec["execution"] = {"dispatched": True, "skip_reason": "", "device_latency_s": dev_s}

            # 4. Post-action visual verification
            if sg.verifier_key == "phone_digits":
                diff_l1 = round(roi_diff_l1(before, after, ROI_PHONE_PNUM), 3)
            else:
                diff_l1 = round(frame_diff_l1(before, after), 3)
            post = self.verifier.verify_subgoal(after, sg)
            self.verifier_queries += 1
            if post.roi_image is not None:
                roi_files.append(self._save_frame(post.roi_image, f"step_{self.step_idx:02d}_post_roi.png"))

            # Update brightness visual servo state when click visibly changed screen
            if sg.verifier_key == "bright_value" and act.uv and diff_l1 >= 0.4 and post.observed_value.isdigit():
                last_slider_uv = act.uv
                last_slider_obs = int(post.observed_value)

            # Pure-vision repeating-digit safeguard for dialpad (e.g. 4000 -> 40000):
            # If the number bar visibly changed after pressing a digit key on a 4+ identical-digit tail
            # and pre-check already showed the exact prior prefix, trust the visual change to avoid double-typing.
            if sg.verifier_key == "phone_digits":
                pref = sg.verifier_args.get("expected_prefix", "")
                if post.status == "achieved" and diff_l1 < 0.25:
                    # Missed tap: display bar did not change at all!
                    post.status = "not_achieved"
                    post.evidence = f"{post.evidence} (视觉差值={diff_l1:.2f}，号码栏未变化，疑似漏点)"
                elif (
                    enable_recovery
                    and post.status == "not_achieved"
                    and diff_l1 >= 0.6
                    and len(pref) >= 5
                    and pref[-4:] == pref[-1] * 4
                    and pref[:-1] in (pre.evidence or "")
                ):
                    post.status = "achieved"
                    post.evidence = f"{post.evidence} (号码栏像素变化={diff_l1:.2f}，确认追加重复位 {pref[-1]} -> {pref})"

            decision = "achieved" if post.status == "achieved" else "continue"
            if post.status == "achieved":
                rec["post_check"] = {"ran": True, "frame_diff_l1": diff_l1, "decision": decision, **post.to_log_dict()}
                self._emit_step(rec, sg_i)
                return True, ""

            # Group C: allows advancing multi-click cyclic/stepper controls, but does NOT retry no-change missed taps
            no_change_thr = 0.35 if sg.verifier_key == "phone_digits" else 1.0
            if not enable_recovery:
                if diff_l1 < no_change_thr:
                    rec["post_check"] = {
                        "ran": True, "frame_diff_l1": diff_l1, "decision": "no_change_fail_no_recovery", **post.to_log_dict()
                    }
                    self._emit_step(rec, sg_i)
                    return False, f"no_change_without_recovery:{sg.subgoal_id}"
                if sg.goal_type in ("cyclic_level", "stepper_or_slider") and attempt < sg.max_attempts:
                    rec["post_check"] = {"ran": True, "frame_diff_l1": diff_l1, "decision": "continue_cyclic_or_stepper", **post.to_log_dict()}
                    self._emit_step(rec, sg_i)
                    continue
                rec["post_check"] = {"ran": True, "frame_diff_l1": diff_l1, "decision": "post_verify_failed", **post.to_log_dict()}
                self._emit_step(rec, sg_i)
                return False, f"post_verify_failed:{sg.subgoal_id}"

            # Group D: Bounded Recovery logic!
            rec_no_change_thr = 0.35 if sg.verifier_key == "phone_digits" else 1.2
            if diff_l1 < rec_no_change_thr:
                self.retries += 1
                if act.uv and last_no_change_uv and math.hypot(act.uv[0] - last_no_change_uv[0], act.uv[1] - last_no_change_uv[1]) < 0.03:
                    no_change_streak += 1
                else:
                    no_change_streak = 1
                last_no_change_uv = act.uv
                if no_change_streak >= 2 and act.uv:
                    blocked_regions.append(act.uv)
                    decision = "blacklist_fake_entry_and_replan"
                else:
                    decision = "retry_suspected_missed_tap"
            else:
                no_change_streak = 0
                last_no_change_uv = None
                if sg.goal_type in ("cyclic_level", "stepper_or_slider"):
                    decision = "continue_cyclic_or_stepper"
                else:
                    self.retries += 1
                    decision = "replan_after_unexpected_change"

            rec["post_check"] = {"ran": True, "frame_diff_l1": diff_l1, "decision": decision, **post.to_log_dict()}
            self._emit_step(rec, sg_i)

        return False, f"max_attempts_exhausted:{sg.subgoal_id}"


def run_episode_with_judge(
    *,
    html_path: str | Path,
    vlm: MaiVlmClient,
    case: dict[str, Any],
    group: str,
    perturbation_name: str,
    out_dir: Path,
) -> dict[str, Any]:
    """Run one isolated episode: execution side sees only Device; judge tracks ground truth separately."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("steps.jsonl", "judge_trace.jsonl"):
        p = out_dir / fn
        if p.exists():
            p.unlink()

    if perturbation_name == "camera_drop15":
        pert = {"camera_degrade": True, "drop_clicks": [], "drop_prob": 0.15}
    elif perturbation_name == "drop15":
        pert = {"camera_degrade": False, "drop_clicks": [], "drop_prob": 0.15}
    else:
        pert = case["perturbations"][perturbation_name]
    img_cond = "camera" if pert.get("camera_degrade", False) else "clean"
    case_seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(case["case_id"])) % 10000
    browser_dev = ChromiumBrowserDevice(html_path, image_condition=img_cond, camera_seed=case_seed)
    wrapper = PerturbedDeviceWrapper(
        browser_dev,
        drop_clicks=pert.get("drop_clicks", []),
        drop_prob=float(pert.get("drop_prob", 0.0)),
        drop_seed=case_seed + 42,
    )
    judge = JudgeChannel(browser_dev, wrapper)

    try:
        initial_truth = judge.preset_state(case.get("initial_state_patch", {}))
        (out_dir / "episode_spec.json").write_text(
            json.dumps(
                {
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "group": group,
                    "perturbation": perturbation_name,
                    "image_condition": img_cond,
                    "instruction": case["instruction"],
                    "initial_state_patch": case.get("initial_state_patch", {}),
                    "max_steps": case["max_steps"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        goal_expr = case["judge"]["goal_expr"]
        inv_expr = case["judge"].get("invariant_expr", "true")
        reached_steps: list[int] = []
        judge_rows: list[dict[str, Any]] = []

        def on_after_step(step_idx: int, sg_idx: int, step_rec: dict[str, Any]) -> None:
            wrapper.set_subgoal_index_for_judge(sg_idx)
            snap = judge.snapshot_state()
            goal_ok = judge.eval_bool(goal_expr)
            inv_ok = judge.eval_bool(inv_expr)
            if goal_ok:
                reached_steps.append(step_idx)
            jrow = {
                "step_idx": step_idx,
                "subgoal_idx": sg_idx,
                "page": snap.get("page"),
                "stub": snap.get("stub"),
                "play": snap.get("m", {}).get("play"),
                "c_on": snap.get("c", {}).get("on"),
                "tL": snap.get("c", {}).get("tL"),
                "seat_fl": snap.get("c", {}).get("seat", {}).get("fl"),
                "seat_fr": snap.get("c", {}).get("seat", {}).get("fr"),
                "wheel": snap.get("v", {}).get("wheel"),
                "bright": snap.get("v", {}).get("bright"),
                "bright_auto": snap.get("v", {}).get("bright_auto"),
                "sentry_on": snap.get("v", {}).get("sentry_on"),
                "phone_num": snap.get("phone", {}).get("num"),
                "phone_call": snap.get("phone", {}).get("call"),
                "nav": snap.get("nav"),
                "goal_satisfied": goal_ok,
                "invariants_held": inv_ok,
                "perturbations_so_far": len(judge.perturbation_events()),
            }
            judge_rows.append(jrow)
            with (out_dir / "judge_trace.jsonl").open("a", encoding="utf-8") as jf:
                jf.write(json.dumps(jrow, ensure_ascii=False) + "\n")

        # Initial goal check before step 1 (for idempotent cases like F04/F05)
        init_goal = judge.eval_bool(goal_expr)
        if init_goal:
            reached_steps.append(0)

        harness = VisualHarness(
            wrapper,
            vlm,
            group=group,
            max_steps=int(case["max_steps"]),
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
            "group": group,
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
            "final_page": final_truth.get("page"),
        }
        (out_dir / "episode_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
    finally:
        browser_dev.close()
