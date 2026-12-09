# OpenCockpit-Harness（开源智能座舱纯视觉闭环 Harness 与评测基准）

<p align="center">
  <b>面向智能座舱 HMI 与具身机械臂点触的纯视觉闭环执行框架、源码驱动微调流水线与抗噪评测基准</b>
</p>

<p align="center">
  <a href="README.md">English README</a> ·
  <a href="docs/ARCHITECTURE.md">架构设计与 2026 前沿调研</a> ·
  <a href="benchmarks/cases_hard_v3.json">OOD 高难长任务集</a> ·
  <a href="LICENSE">Apache-2.0 协议</a>
</p>

<p align="center">
  <img src="assets/benchmark_overview.svg" alt="OpenCockpit-Harness 评测总览" width="100%"/>
</p>

> **声明**：本项目内置的 `sim/hmi/` 为受现代新能源智能座舱启发、完全去品牌化的轻量级开源 HTML/JS 仿真车机前端，仅供学术研究、GUI Agent 算法评测与自动化点触测试使用，与任何汽车厂商无关。

---

## 核心特性

即使经过微调的 9B VLM 单步定位精度已达 **99.36%**，在长程物理点触场景下“开环盲走”仍会迅速崩溃：15 步任务理论连乘上限不足 86%，一旦叠加**真实手腕相机高斯噪声与 15% 机械臂物理漏点**，开环成功率会跌至 **0–8%**。

**OpenCockpit-Harness** 严格遵循**纯视觉闭环隔离契约**（执行侧仅看 `1280×800` RGB 图像与自身历史，严禁访问 DOM 或车机状态；真值仅在独立 `JudgeChannel` 中用于确定性打分），提供四位一体的完整开源方案：

1. **零重依赖轻量智能座舱靶场（`sim/hmi/`）**：纯 Web + Playwright，秒级重置任意车机状态，内置手腕相机退化、确定性漏点与 15% 随机物理漏点注入器。
2. **源码驱动零人工标注 SFT 管线（`carbench/`）**：直接渲染车机前端源码自动生成 `1,200` 状态屏、`11,723` 条“定位 + 滑条 + 视觉核验”联合微调数据（严格排除 4 个留出评估页），4 卡 BF16 LoRA 仅训 400 步即可将 `MAI-Gym-9B` 短任务定位从 **`86.61%` 拉升至 `99.36%`**（空调、深色、留出页均达 **`100%`**）。
3. **融合 2026 前沿论文的纯视觉闭环 Harness v3（`harness/v3_*.py`）**：
   - **三模式通用动态规划器（`--planner {hybrid,vlm,rule}`）**：支持零正则纯 VLM 动态 JSON 拆解（`--planner vlm`，可直接用于任意第三方 Web/App 或口语模糊指令）、快速确定性 UI 原语编译（`rule`）及自动升级的 `hybrid` 模式；
   - **相机噪声免疫 EFR 视觉差分（`v3_visual_diff.py`）**：`5×5` 高斯去噪 + 自适应帧间中位数噪声基底扣除，在 `N(0, 3.0)` 手腕相机噪声下漏点与真实按钮变化信噪比达 **2,121×**，自动生成 `Before | After` 证据拼贴卡并内置 LGWM 异常全屏跳页守卫；
   - **System 1/2 自适应闭环路由（`v3_runner.py`）**：信念状态剪枝冗余 `pre_check` + 非循环控件零 VLM 延迟原地漏点快重击 + Coarse-to-Fine 2× 锐化放大精定位 + 1D 滑条视觉伺服 + `dHash` 停滞回溯。
4. **Sim-to-Real 一键接真实机械臂（`harness/real_arm_template.py`）**：提供标准 `PhysicalArmDevice` 模板（四角单应性矫正 + 机械臂运动学映射），替换底层 `Device` 即可零改动部署到 PiPER 等真实机械臂。

---

## 实测效果一览（统一 `MAI-Gym-9B` 微调底座）

- **短任务 392 目标单步定位（清晰 + 模拟相机 784 次）**：零样本 `86.61%` → 源码微调后 **`99.36%`**（纯图标模拟相机 `63.41% → 98.37%`，空调/深色/留出页均为 **`100.0%`**）。
- **OOD 高难 12 题长任务（`H01–H12`，`clean` / `camera_drop15`）**：
  - `clean`：开环 A `58.3%` / Harness v2 `58.3%` → **Harness v3 `12/12 (100.0%，+41.7 pp)`**，VLM 调用 **`-49.1%`**，中位耗时 **`-43.3%`**；
  - `camera_drop15`：开环 A `8.3%` / Harness v2 `58.3%` → **Harness v3 `12/12 (100.0%，+91.7 pp)`**，物理漏点恢复 **`7/7 (100.0%)`**，VLM 调用 **`-57.1%`**，P95 延迟 **`-40.5%`**。
- **冻结 12 题回归集（`F01–F12`，`clean` / `camera_drop15`）**：**`24/24 (100.0%)`** 零退化，VLM 调用减少 `16–29%`，P95 延迟降低 `16–24%`。

---

## 快速上手

```bash
# 1. 安装依赖并运行单元测试
make install
make test

# 2. 本地浏览器打开仿真车机前端 (http://127.0.0.1:8765)
make sim

# 3. 启动多卡推理服务并运行 Harness v3 对比评测（支持 hybrid / vlm / rule）
bash scripts/serve_hf.sh ./models/MAI-Gym-9B-opencockpit-merged 8802 0,1,2,3 mai-gym-9b-lora
BASE_URL=http://127.0.0.1:8802/v1 MODEL=mai-gym-9b-lora PLANNER=hybrid make eval-v3
```

详细架构、2026 论文对应关系与全量实验数据请参阅 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。
