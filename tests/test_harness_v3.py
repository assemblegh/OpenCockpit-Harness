"""Unit tests for OpenCockpit-Harness v3 planner, belief state, benchmarks, and visual diff."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "carbench"))

from v3_belief_planner import (  # noqa: E402
    BeliefState,
    TransitionRecord,
    compile_v3_program,
    compile_v3_program_dynamic,
    parse_vlm_plan_json,
)


class _DummyVlm:
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.calls = 0

    def plan_subgoals(self, image, instruction: str) -> tuple[str, float]:
        self.calls += 1
        return self.payload, 0.05


class TestBenchmarksAndPlanner(unittest.TestCase):
    def test_benchmark_json_integrity_and_neutrality(self) -> None:
        for fn, expected_n in (("cases_freeze_v1.json", 12), ("cases_hard_v3.json", 12)):
            p = ROOT / "benchmarks" / fn
            text = p.read_text(encoding="utf-8")
            self.assertNotIn("理想", text)
            self.assertNotIn("L8", text)
            data = json.loads(text)
            cases = data["cases"]
            self.assertEqual(len(cases), expected_n)
            for c in cases:
                for req in ("case_id", "category", "instruction", "judge", "max_steps"):
                    self.assertIn(req, c)
                self.assertIn("goal_expr", c["judge"])

    def test_universal_rule_compiler_on_all_24_cases(self) -> None:
        for fn in ("cases_freeze_v1.json", "cases_hard_v3.json"):
            cases = json.loads((ROOT / "benchmarks" / fn).read_text(encoding="utf-8"))["cases"]
            for c in cases:
                specs = compile_v3_program(c["instruction"])
                self.assertGreaterEqual(len(specs), 1, f"Empty plan for {c['case_id']}")
                self.assertTrue(
                    all(s.goal_type != "generic" for s in specs),
                    f"Unexpected generic fallback in {c['case_id']}: {[(s.clause, s.goal_type) for s in specs]}",
                )

    def test_f11_temperature_regex_no_digit_eating(self) -> None:
        specs = compile_v3_program("把空调主驾温度调到 25.0 度，打开方向盘加热，然后回到桌面并暂停音乐")
        keys = [s.verifier_key for s in specs]
        self.assertEqual(keys, ["page_check", "climate_temp", "wheel_heat", "page_check", "music_play"])
        self.assertAlmostEqual(float(specs[1].verifier_args["target"]), 25.0)

    def test_vlm_plan_json_parser_with_markdown_fences(self) -> None:
        raw = """```json
        [
          {"clause": "打开空调", "goal_type": "open_page_or_app", "action_prompt": "点击“空调”按钮",
           "expected_page": "climate", "target_entity": "空调", "desired_value": "climate",
           "verifier_key": "page_check", "verifier_args": {"target_page": "climate"}},
          {"clause": "调高温度", "goal_type": "stepper_or_slider", "action_prompt": "点击主驾温度的调高按钮",
           "expected_page": "climate", "target_entity": "主驾温度", "desired_value": "26.0",
           "verifier_key": "climate_temp", "verifier_args": {"side": "tL", "side_cn": "主驾", "target": 26.0}}
        ]
        ```"""
        specs = parse_vlm_plan_json(raw)
        self.assertEqual(len(specs), 2)
        self.assertEqual(specs[0].verifier_key, "page_check")
        self.assertEqual(specs[1].verifier_args["target"], 26.0)

    def test_dynamic_planner_modes_vlm_and_hybrid(self) -> None:
        vlm_json = json.dumps([
            {
                "clause": "打开空调页面",
                "goal_type": "open_page_or_app",
                "action_prompt": "点击“空调”按钮",
                "expected_page": "climate",
                "target_entity": "空调",
                "desired_value": "climate",
                "verifier_key": "page_check",
                "verifier_args": {"target_page": "climate"},
            }
        ], ensure_ascii=False)
        dummy = _DummyVlm(vlm_json)

        # Pure VLM mode calls VLM even for structured commands
        specs_vlm, used_vlm = compile_v3_program_dynamic("打开空调", planner_mode="vlm", vlm=dummy, image=object())
        self.assertEqual(used_vlm, "vlm")
        self.assertEqual(dummy.calls, 1)
        self.assertEqual(len(specs_vlm), 1)

        # Hybrid mode uses deterministic compiler for structured commands (0 VLM calls)
        specs_hyb1, used_hyb1 = compile_v3_program_dynamic("打开空调", planner_mode="hybrid", vlm=dummy, image=object())
        self.assertEqual(used_hyb1, "rule")
        self.assertEqual(dummy.calls, 1)
        self.assertGreaterEqual(len(specs_hyb1), 1)

        # Hybrid mode automatically escalates colloquial/open-ended commands to VLM planner
        specs_hyb2, used_hyb2 = compile_v3_program_dynamic(
            "车里太闷了，帮我弄舒服一点", planner_mode="hybrid", vlm=dummy, image=object()
        )
        self.assertEqual(used_hyb2, "vlm_hybrid")
        self.assertEqual(dummy.calls, 2)
        self.assertEqual(specs_hyb2[0].verifier_key, "page_check")

    def test_belief_state_blacklist_and_stagnation(self) -> None:
        bs = BeliefState(instruction="test")
        for _ in range(3):
            bs.observe_frame("ffff0000ffff0000", "home")
        self.assertEqual(bs.stagnation_count_for_current(lambda a, b: 0 if a == b else 64), 3)
        bs.record_transition(TransitionRecord(
            dhash="ffff0000ffff0000", uv=(0.50, 0.50), transition_class="no_change",
            local_diff_l1=0.0, global_diff_l1=0.0, outcome="blacklisted",
        ))
        self.assertTrue(bs.is_coord_blacklisted((0.51, 0.50)))
        self.assertFalse(bs.is_coord_blacklisted((0.80, 0.80)))


class TestVisualDiffOptional(unittest.TestCase):
    def test_noise_immune_visual_diff_snr(self) -> None:
        try:
            import numpy as np
            from PIL import Image
            from common import camera_degrade_eval
            from v3_visual_diff import extract_visual_diff
        except ImportError:
            self.skipTest("numpy/cv2/PIL not installed in lightweight environment")

        base = np.full((800, 1280, 3), 235, dtype=np.uint8)
        base[300:360, 700:840] = [220, 224, 232]
        changed = base.copy()
        changed[300:360, 700:840] = [10, 107, 255]

        c1 = Image.fromarray(camera_degrade_eval(base, seed=1)[:, :, ::-1])
        c2 = Image.fromarray(camera_degrade_eval(base, seed=2)[:, :, ::-1])
        c3 = Image.fromarray(camera_degrade_eval(changed, seed=3)[:, :, ::-1])

        ev_drop = extract_visual_diff(c1, c2, click_uv=(0.60, 0.41))
        ev_real = extract_visual_diff(c1, c3, click_uv=(0.60, 0.41))
        self.assertEqual(ev_drop.transition_class, "no_change")
        self.assertEqual(ev_real.transition_class, "local_widget")
        self.assertGreater(ev_real.local_click_diff_l1, ev_drop.local_click_diff_l1 * 100.0)


if __name__ == "__main__":
    unittest.main()
