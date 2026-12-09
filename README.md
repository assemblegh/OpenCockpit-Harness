# OpenCockpit-Harness

<p align="center">
  <b>Pure-Vision Closed-Loop Execution Harness & Source-Driven Fine-Tuning Benchmark for Smart-Cockpit HMI and Embodied Robotic Touchscreen Operation</b>
</p>

<p align="center">
  <a href="README_zh.md">中文文档</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture & 2026 Literature Survey</a> ·
  <a href="benchmarks/cases_hard_v3.json">OOD Hard Benchmark</a> ·
  <a href="LICENSE">Apache-2.0 License</a>
</p>

<p align="center">
  <img src="assets/benchmark_overview.svg" alt="OpenCockpit-Harness Benchmark Highlights" width="100%"/>
</p>

> **Disclaimer**: `sim/hmi/` is a lightweight, brand-neutral HTML/JS smart-cockpit HMI simulator inspired by modern EV infotainment layouts, built strictly for academic research, VLM grounding evaluation, and automated robotic GUI testing. It is not affiliated with or endorsed by any automaker.

---

## Why OpenCockpit-Harness?

Even when a fine-tuned 9B VLM reaches **99.36%** single-step grounding accuracy, open-loop execution collapses on long-horizon physical touchscreen tasks:
- Over a 15-step workflow, open-loop compounding caps accuracy at $0.99^{15} \approx 86\%$.
- Under realistic **wrist-camera sensor noise + 15% physical missed taps** (e.g., robotic stylus bounce or capacitive rejection), open-loop success plunges to **0–8%**.

**OpenCockpit-Harness** solves this end-to-end under a **strict Pure-Vision Isolation Contract** (the agent & harness see *only* `1280×800` RGB frames, the user instruction, and action history; simulator ground truth is isolated inside `JudgeChannel` solely for independent scoring):

1. **Zero-Heavy-Emulator Smart-Cockpit Testbed (`sim/hmi/`)**: Pure HTML/CSS/JS + Playwright (`1280×800`), supporting instant state presetting, deterministic scoring (`goal_expr` + `invariant_expr`), wrist-camera degradation, and physical missed-tap injection (`missed_tap_once`, `camera_drop15`).
2. **Source-Driven Synthetic SFT Pipeline (`carbench/`)**: Automatically renders `1,200` randomized cockpit states directly from the HMI frontend source to synthesize `11,723` joint grounding + visual-verification samples (strictly excluding 4 held-out pages), lifting `MAI-Gym-9B` from **`86.61%` → `99.36%`** on 784 clean/camera targets (**`100%`** on climate, dark mode, text, and held-out pages).
3. **Pure-Vision Closed-Loop Harness v3 (`harness/v3_*.py`)**: Synthesizes 2026 GUI-agent advances (`AgentProg`, `Evidence-First Reflection`, `VisCritic`, `RegionFocus`, `LoopRoute`, `LGWM`, `BacktrackAgent`):
   - **Dynamic Multi-Mode Planner (`--planner {hybrid,vlm,rule}`)**: Supports pure VLM JSON decomposition (`--planner vlm`, zero regexes for arbitrary third-party UIs or colloquial prompts), fast deterministic UI primitives (`rule`), or automatic `hybrid` escalation.
   - **Noise-Calibrated Evidence-First Visual Diff (`v3_visual_diff.py`)**: `5×5` Gaussian denoising + adaptive per-frame median noise-floor subtraction achieves **2,121× SNR** under wrist-camera `N(0, 3.0)` noise (dropped click `local=0.010` vs real toggle `local=21.213`), plus Before/After evidence cards and unintended full-page jump guards.
   - **System 1/2 Adaptive Router (`v3_runner.py`)**: Belief-state pre-check pruning + zero-VLM fast missed-tap retry (with cyclic-level overshoot guard) + Coarse-to-Fine 2× zoom grounding (`v3_zoom_grounder.py`) + 1D pure-vision slider servoing + visual `dHash` stagnation backtracking.
4. **Sim-to-Real Robotic Arm Ready (`harness/real_arm_template.py`)**: Swap `ChromiumBrowserDevice` for `PhysicalArmDevice` (4-corner homography rectification + arm kinematics) with **zero changes** to the closed-loop harness.

---

## System Architecture

```mermaid
flowchart TB
    HMI["Smart-Cockpit Web HMI Simulator\n(sim/hmi, 1280x800 RGB)"] <--> DEV["Device Interface (device.py)\nSimulated Camera + 15% Physical Drop\n(or PhysicalArmDevice)"]
    DEV <-->|"RGB Screenshot & click(u,v) ONLY"| ROUTER["Harness v3 System 1/2 Router\n(v3_runner.py)"]
    PLAN["BeliefState + Dynamic Planner\n(v3_belief_planner.py: hybrid / vlm / rule)"] --> ROUTER
    ROUTER <--> ZOOM["Coarse-to-Fine 2x Zoom Grounder\n(v3_zoom_grounder.py)"]
    ROUTER <--> EFR["Noise-Immune EFR Diff & Critic\n(v3_visual_diff.py + verifier.py)"]
    ZOOM <--> VLM["OpenAI-Compatible VLM Server\n(scripts/serve_hf.py / vLLM)"]
    EFR <--> VLM
    HMI -.->|"Strictly Isolated Ground Truth"| JUDGE["Independent JudgeChannel\ngoal_expr && invariant_expr"]
```

---

## Quantitative Benchmark Results (`MAI-Gym-9B` Backbone)

### 1. Short-Task Single-Step Grounding (392 Targets × Clean / Simulated Wrist Camera)

| Split | Targets | Zero-Shot (`clean`) | LoRA (`clean`) | Zero-Shot (`camera`) | LoRA (`camera`) |
|---|---:|---:|---:|---:|---:|
| **All Targets** | 392 | `86.99%` | **`99.23%`** (+12.2 pp) | `86.22%` | **`99.49%`** (+13.3 pp) |
| **Pure Icons** | 123 | `69.92%` | **`97.56%`** (+27.6 pp) | `63.41%` | **`98.37%`** (+35.0 pp) |
| **Text Controls** | 269 | `94.80%` | **`100.0%`** | `96.65%` | **`100.0%`** |
| **Climate Page** | 90 | `63.33%` | **`100.0%`** (+36.7 pp) | `64.44%` | **`100.0%`** (+35.6 pp) |
| **Dark Theme** | 110 | `78.18%` | **`100.0%`** (+21.8 pp) | `76.36%` | **`100.0%`** (+23.6 pp) |
| **Held-Out Pages** | 31 | `96.77%` | **`100.0%`** | `100.0%` | **`100.0%`** |
| **Combined** | **784** | `86.61%` | **`99.36%` (+12.75 pp)** | — | — |

### 2. Long-Horizon Paired Evaluation: OOD Hard Suite (`H01–H12`) & Frozen Suite (`F01–F12`)

| Suite & Perturbation | Group | Success Rate | False Completion | Missed-Tap Recovery | Mean VLM Calls | Median Wall (s) | P95 Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **OOD Hard (`clean`)** | Open-Loop (A) | `7/12 (58.3%)` | `12.5%` | — | `7.83` | `44.95` | `64.50` |
| | Harness v2 (D) | `7/12 (58.3%)` | `25.0%` | — | `18.50` | `48.99` | `75.27` |
| | **Harness v3** | **`12/12 (100.0%)`** | **`0.0%`** | — | **`9.42 (-49.1%)`** | **`27.76 (-43.3%)`** | **`57.51`** |
| **OOD Hard (`camera_drop15`)** | Open-Loop (A) | `1/12 (8.3%)` | `80.0%` | `0/7 (0.0%)` | `7.42` | `50.55` | `81.70` |
| | Harness v2 (D) | `7/12 (58.3%)` | `0.0%` | `4/8 (50.0%)` | `20.58` | `67.46` | `103.50` |
| | **Harness v3** | **`12/12 (100.0%)`** | **`0.0%`** | **`7/7 (100.0%)`** | **`8.83 (-57.1%)`** | **`38.17 (-43.4%)`** | **`61.62 (-40.5%)`** |
| **Frozen (`clean`)** | Harness v2 → **v3** | `12/12` → **`12/12 (100.0%)`** | `0.0%` | — | `11.42` → **`9.58 (-16.1%)`** | `31.58` → **`27.73`** | `84.88` → **`70.99`** |
| **Frozen (`camera_drop15`)** | Harness v2 → **v3** | `12/12` → **`12/12 (100.0%)`** | `0.0%` | `4/4` → **`4/4 (100.0%)`** | `13.92` → **`9.83 (-29.4%)`** | `40.62` → **`32.90`** | `127.90` → **`96.86 (-24.3%)`** |

---

## Visual Evidence Cards (Generated Automatically by Harness v3)

| Mid-Task Dark Mode Switch (`H07`, `camera_drop15`) | Held-Out Subtab Option Switch (`H10`, `camera_drop15`) | Cyclic Seat-Heat Grounding vs Vent Distractor (`F07`) |
|---|---|---|
| ![EFR Dark Mode](assets/efr_card_dark_mode.png) | ![EFR Held-out Subtab](assets/efr_card_heldout_subtab.png) | ![Climate Seat Heat Grounding](assets/climate_seat_heat_grounding.png) |

---

## Quick Start

### 1. Install & Run Unit Tests
```bash
git clone https://github.com/assemblegh/OpenCockpit-Harness.git
cd OpenCockpit-Harness
make install
make test
```

### 2. Preview the Smart-Cockpit HMI Simulator Locally
```bash
make sim
# Open http://127.0.0.1:8765 in any browser
```

### 3. Serve Any OpenAI-Compatible GUI VLM & Run Harness v3
```bash
# Option A: Serve local HuggingFace Qwen3.5 / MAI-Gym-9B weights across GPUs 0,1,2,3
bash scripts/serve_hf.sh ./models/MAI-Gym-9B-opencockpit-merged 8802 0,1,2,3 mai-gym-9b-lora

# Option B: Point directly to any existing vLLM / OpenAI-compatible VLM endpoint
# Choose --planner hybrid (default), --planner vlm (zero-regex general UI), or --planner rule
BASE_URL=http://127.0.0.1:8802/v1 MODEL=mai-gym-9b-lora PLANNER=hybrid make eval-v3
```

### 4. End-to-End Source-Driven SFT + Evaluation Pipeline
```bash
BASE_MODEL=./models/MAI-Gym-9B make pipeline
```

### 5. Deploy onto a Physical Robotic Arm (Sim-to-Real)
Implement camera capture and arm kinematics callbacks using [`harness/real_arm_template.py`](harness/real_arm_template.py):
```python
from harness.mai_client import MaiVlmClient
from harness.real_arm_template import PhysicalArmDevice, ScreenCalibration
from harness.v3_runner import VisualHarnessV3

dev = PhysicalArmDevice(calib=ScreenCalibration(...), capture_bgr_fn=get_wrist_frame, move_to_xyz_fn=arm.move_xyz)
vlm = MaiVlmClient("http://127.0.0.1:8802/v1", "mai-gym-9b-lora")
harness = VisualHarnessV3(dev, vlm, planner_mode="hybrid")
result = harness.run("打开空调，把主驾温度调到 25.0 度，再打开方向盘加热")
```

---

## Repository Layout

```text
OpenCockpit-Harness/
├── sim/hmi/                     # Brand-neutral smart-cockpit Web HMI simulator
├── carbench/                    # Source-driven SFT generator, 392-target short eval, DDP LoRA trainer
├── harness/
│   ├── device.py                # Device abstraction + PerturbedDeviceWrapper + isolated JudgeChannel
│   ├── mai_client.py            # Unified OpenAI-compatible policy / verifier / VLM-planner client
│   ├── v3_visual_diff.py        # Denoised EFR multi-scale diff, dHash, Before/After evidence cards
│   ├── v3_belief_planner.py     # BeliefState ledger + hybrid/VLM/rule universal milestone planner
│   ├── v3_zoom_grounder.py      # Coarse-to-Fine 2x sharpened zoom grounding
│   ├── v3_runner.py             # System 1/2 adaptive closed-loop Harness v3 engine
│   ├── real_arm_template.py     # Drop-in Sim-to-Real robotic arm + wrist camera adapter
│   └── eval_v3_compare.py       # Paired multi-process benchmark runner (--resume supported)
├── benchmarks/
│   ├── cases_freeze_v1.json     # 12 frozen regression cases (F01–F12)
│   └── cases_hard_v3.json       # 12 OOD multi-level long-horizon stress cases (H01–H12)
├── scripts/                     # Multi-GPU HF server & end-to-end automation scripts
├── tests/                       # Unit tests & GitHub Actions CI
├── assets/                      # Vector benchmark chart & real EFR visual evidence cards
└── docs/                        # Detailed architecture & 2026 literature survey
```

---

## License

Released under the [Apache License 2.0](LICENSE).
