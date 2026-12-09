# OpenCockpit-Harness v3: Architecture & 2026 Literature Foundation

## 1. Pure-Vision Isolation Contract

To guarantee true Sim-to-Real transferability to physical robotic arms (e.g., 6-DOF manipulators with wrist-mounted cameras), `OpenCockpit-Harness` enforces a strict architectural separation:

- **Execution Side (`Device` + `VisualHarnessV3`)**: Receives ONLY the natural-language instruction, `1280×800` RGB screenshots (`device.screenshot()`), its own past actions, and pure-vision verification/diff outputs. Zero access to DOM, JavaScript state, or perturbation logs.
- **Evaluation Side (`JudgeChannel`)**: Independently inspects simulator ground truth (`window.hmi.S`), evaluates `goal_expr && invariant_expr`, and audits physical missed-tap recovery.

## 2. Grounding in 2026 GUI Agent Research

| Research Direction (2026) | Representative Works | Implementation in `OpenCockpit-Harness` v3 |
|---|---|---|
| **Program-Guided Belief State & Context Governance** | *AgentProg* (MobiSys 2026), *Self-GC* (Jul 2026), *Action-Conditioned Bisimulation* | `harness/v3_belief_planner.py`: explicit `BeliefState` ledger (`current_page`, `confirmed_facts`, `blocked_by_dhash`, `transition_memory`) + hybrid VLM/primitive planner (`--planner {hybrid,vlm,rule}`). |
| **Evidence-First Reflection & Visual State Comparison** | *Evidence-First Reflection (EFR)* (Aug 2026), *VisCritic* (Jun 2026), *LGWM* (Oct 2026) | `harness/v3_visual_diff.py`: 5×5 Gaussian denoising + adaptive median noise-floor subtraction (2,121× SNR under `N(0,3.0)` wrist-camera noise), automatic `Before \| After` zoomed evidence cards, and unintended full-page jump transition guard. |
| **Visual Test-Time Scaling (Zoom Grounding)** | *RegionFocus* (ICCV), *GTA1* (ICLR) | `harness/v3_zoom_grounder.py`: Coarse-to-Fine 2× sharpened local ROI cropping & exact inverse global coordinate projection on retries/near-misses. |
| **System 1/2 Dynamic Routing & Stagnation Backtracking** | *LoopRoute* & *WM-IncPRM* (Nov 2026), *BacktrackAgent*, *PreFlect* (Feb 2026), *Efficient GUI Agents Survey* (Sep 2026) | `harness/v3_runner.py`: belief-guided redundant `pre_check` pruning, zero-VLM fast missed-tap retry (guarded against `cyclic_level` overshoot), `dHash` stagnation detection, explicit root-page `BACKTRACK`, and prospective `PreFlect` hints. |

## 3. Noise-Calibrated Visual Diff Design

Raw frame-to-frame L1 pixel difference fails under physical camera sensor noise: two identical screens corrupted by independent `N(0, 3.0)` Gaussian noise exhibit raw L1 `~3.38`, masking physical missed taps. `v3_visual_diff.py` resolves this cleanly:

1. Applies a `5×5` Gaussian blur ($\sigma=1.4$) to both `before` and `after` RGB frames (attenuating independent pixel noise by $\sim 5\times$ while preserving UI widgets).
2. Masks the top status bar (`v < 0.06`) and transient toast region (`v < 0.105, u ∈ [0.28, 0.72]`).
3. Estimates per-frame background noise floor via the spatial median `noise_floor = median(diff_gray)` and computes excess signal `max(0, diff_gray - (2.4 * min(noise_floor, 2.5) + 0.6))`.
4. Evaluates multi-scale excess metrics across the full frame, left/right panes, and a tight click neighborhood (`±5.5% W × ±6.5% H`), yielding `local = 0.010` for dropped clicks vs `local = 21.213` for real pill toggles under simulated wrist-camera noise.

## 4. Sim-to-Real Deployment Checklist

1. Calibrate 4 screen corners in the wrist camera view and 3 planar anchor vectors in the robotic arm base frame (`ScreenCalibration` in `harness/real_arm_template.py`).
2. Instantiate `PhysicalArmDevice` and pass it into `VisualHarnessV3(dev, vlm, planner_mode="hybrid")`.
3. For real-time latency optimization (<1s/step), deploy the merged BF16 weights with FP8/AWQ quantization via vLLM or TensorRT-LLM on an edge GPU.
