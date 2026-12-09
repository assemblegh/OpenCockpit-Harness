"""Paired Head-to-Head Evaluation Runner: Group A (Open-Loop) vs Harness v2 (D) vs Harness v3 (V3)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from mai_client import MaiVlmClient
from runner import run_episode_with_judge
from v3_runner import run_v3_episode_with_judge


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _run_one(task: dict[str, Any]) -> dict[str, Any]:
    ep_dir = Path(task["ep_dir"])
    if task.get("resume") and (ep_dir / "episode_result.json").exists():
        return json.loads((ep_dir / "episode_result.json").read_text(encoding="utf-8"))
    vlm = MaiVlmClient(task["base_url"], task["model"], enable_thinking=task["enable_thinking"])
    g = task["group"]
    if g == "V3":
        return run_v3_episode_with_judge(
            html_path=Path(task["html_path"]),
            vlm=vlm,
            case=task["case"],
            perturbation_name=task["perturbation"],
            out_dir=ep_dir,
            planner_mode=task.get("planner_mode", "hybrid"),
        )
    return run_episode_with_judge(
        html_path=Path(task["html_path"]),
        vlm=vlm,
        case=task["case"],
        group=g,
        perturbation_name=task["perturbation"],
        out_dir=ep_dir,
    )


def aggregate_metrics(results: list[dict[str, Any]], groups: list[str], perturbations: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for pert in perturbations:
        summary[pert] = {}
        for g in groups:
            sub = [r for r in results if r["perturbation"] == pert and r["group"] == g]
            n = len(sub)
            succ = sum(1 for r in sub if r["judge_success"])
            declared_succ = sum(1 for r in sub if r["agent_declared_status"] == "success")
            false_comp = sum(1 for r in sub if r["false_completion"])
            reversals = sum(1 for r in sub if r["goal_reversal_occurred"])
            pert_trig = sum(1 for r in sub if r["perturbation_triggered_count"] > 0)
            pert_rec = sum(1 for r in sub if r["perturbation_triggered_count"] > 0 and r["perturbation_recovered"])
            latencies = [r["metrics"]["wall_time_s"] for r in sub]
            v3_fast = sum((r.get("v3_telemetry") or {}).get("total_fast_retries", 0) for r in sub)
            v3_zoom = sum((r.get("v3_telemetry") or {}).get("total_zoom_groundings", 0) for r in sub)
            v3_bt = sum((r.get("v3_telemetry") or {}).get("total_backtracks", 0) for r in sub)
            v3_pruned = sum((r.get("v3_telemetry") or {}).get("total_pruned_prechecks", 0) for r in sub)
            summary[pert][g] = {
                "success": succ,
                "total": n,
                "success_rate_pct": round(100.0 * succ / n, 1) if n else 0.0,
                "false_completions": false_comp,
                "declared_success": declared_succ,
                "false_completion_rate_pct": round(100.0 * false_comp / declared_succ, 1) if declared_succ else 0.0,
                "goal_reversals": reversals,
                "missed_tap_recovered": pert_rec,
                "missed_tap_triggered": pert_trig,
                "missed_tap_recovery_pct": round(100.0 * pert_rec / pert_trig, 1) if pert_trig else None,
                "mean_actions": round(float(np.mean([r["metrics"]["dispatched_actions"] for r in sub])), 2) if n else 0.0,
                "mean_policy_queries": round(float(np.mean([r["metrics"]["policy_queries"] for r in sub])), 2) if n else 0.0,
                "mean_verifier_queries": round(float(np.mean([r["metrics"]["verifier_queries"] for r in sub])), 2) if n else 0.0,
                "mean_total_vlm_calls": round(float(np.mean([r["metrics"]["policy_queries"] + r["metrics"]["verifier_queries"] for r in sub])), 2) if n else 0.0,
                "median_wall_s": round(float(np.median(latencies)), 2) if latencies else 0.0,
                "p95_wall_s": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
                "v3_fast_retries_total": v3_fast,
                "v3_zoom_groundings_total": v3_zoom,
                "v3_backtracks_total": v3_bt,
                "v3_pruned_prechecks_total": v3_pruned,
            }
        if "D" in groups and "V3" in groups:
            by_v2 = {r["case_id"]: r["judge_success"] for r in results if r["perturbation"] == pert and r["group"] == "D"}
            by_v3 = {r["case_id"]: r["judge_success"] for r in results if r["perturbation"] == pert and r["group"] == "V3"}
            shared = sorted(set(by_v2) & set(by_v3))
            fixed = [cid for cid in shared if not by_v2[cid] and by_v3[cid]]
            regressed = [cid for cid in shared if by_v2[cid] and not by_v3[cid]]
            summary[pert]["paired_v2_to_v3"] = {
                "fixed_count": len(fixed),
                "fixed_cases": fixed,
                "regressed_count": len(regressed),
                "regressed_cases": regressed,
                "net_gain": len(fixed) - len(regressed),
                "delta_pp": round(100.0 * (len(fixed) - len(regressed)) / max(1, len(shared)), 1),
            }
    return summary


def format_markdown(suite_id: str, summary: dict[str, Any], results: list[dict[str, Any]], groups: list[str], perturbations: list[str]) -> str:
    lines = [f"# Harness v2 vs v3 配对评测报告（`{suite_id}`）", ""]
    for pert in perturbations:
        lines.append(f"## 扰动条件：`{pert}`")
        lines.append("")
        lines.append("| 组别 | 最终成功率 | 错误完成率 | 达成后反转 | 漏点恢复率 | 平均动作 | 平均VLM总调用 | 中位耗时(s) | P95耗时(s) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for g in groups:
            s = summary[pert][g]
            rec_str = f"{s['missed_tap_recovered']}/{s['missed_tap_triggered']} ({s['missed_tap_recovery_pct']}%)" if s["missed_tap_triggered"] else "-"
            label = {"A": "A (开环基线)", "D": "D (Harness v2)", "V3": "**V3 (Harness v3)**"}.get(g, g)
            lines.append(
                f"| {label} | {s['success']}/{s['total']} ({s['success_rate_pct']}%) | "
                f"{s['false_completions']}/{s['declared_success']} ({s['false_completion_rate_pct']}%) | "
                f"{s['goal_reversals']} | {rec_str} | {s['mean_actions']} | {s['mean_total_vlm_calls']} | "
                f"{s['median_wall_s']} | {s['p95_wall_s']} |"
            )
        if "paired_v2_to_v3" in summary[pert]:
            p = summary[pert]["paired_v2_to_v3"]
            lines.append("")
            lines.append(
                f"- **配对增益（Harness v2 → v3）**：净增 `{p['net_gain']:+d}`（`{p['delta_pp']:+.1f}` 个百分点），"
                f"v3 新修复 `{p['fixed_count']}` 例 {p['fixed_cases']}，退化 `{p['regressed_count']}` 例 {p['regressed_cases']}。"
            )
        if "V3" in groups:
            sv3 = summary[pert]["V3"]
            lines.append(
                f"- **Harness v3 机制统计**：零VLM漏点快重击 `{sv3['v3_fast_retries_total']}` 次，"
                f"Coarse-to-Fine Zoom `{sv3['v3_zoom_groundings_total']}` 次，"
                f"显式 Backtrack `{sv3['v3_backtracks_total']}` 次，"
                f"信念剪枝冗余 Pre-check `{sv3['v3_pruned_prechecks_total']}` 次。"
            )
        lines.append("")
        lines.append("### 逐题明细")
        lines.append("")
        lines.append("| 用例 | 指令 | " + " | ".join(f"Group {g}" for g in groups) + " |")
        lines.append("|---|---|" + "|".join("---" for _ in groups) + "|")
        case_ids = []
        for r in results:
            if r["perturbation"] == pert and r["case_id"] not in case_ids:
                case_ids.append(r["case_id"])
        for cid in case_ids:
            rmap = {r["group"]: r for r in results if r["perturbation"] == pert and r["case_id"] == cid}
            instr = next(iter(rmap.values()))["instruction"]
            cells = []
            for g in groups:
                r = rmap.get(g)
                if not r:
                    cells.append("-")
                elif r["judge_success"]:
                    cells.append(f"PASS ({r['metrics']['dispatched_actions']}步, {r['metrics']['wall_time_s']:.1f}s)")
                else:
                    cells.append(f"FAIL ({r['failure_category']})")
            lines.append(f"| {cid} | {instr} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="mai-gym-9b-lora")
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default="A,D,V3")
    ap.add_argument("--perturbations", default="clean,camera_drop15")
    ap.add_argument("--case-ids", default="")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--planner", choices=["hybrid", "vlm", "rule"], default="hybrid",
                    help="Harness v3 planner mode: hybrid (default), vlm (zero-regex dynamic), or rule (deterministic)")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Reuse existing episode_result.json if present")
    args = ap.parse_args()

    html_path = Path(args.html).resolve()
    cases_data = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    cases = cases_data["cases"]
    if args.case_ids:
        wanted = set(args.case_ids.split(","))
        cases = [c for c in cases if c["case_id"] in wanted]

    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    perturbations = [p.strip() for p in args.perturbations.split(",") if p.strip()]
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "suite_id": cases_data.get("suite_id"),
        "model": args.model,
        "groups": groups,
        "perturbations": perturbations,
        "workers": args.workers,
        "frontend_index_sha256": sha256_file(html_path),
        "frontend_app_js_sha256": sha256_file(html_path.parent / "app.js"),
        "num_cases": len(cases),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    tasks: list[dict[str, Any]] = []
    for pert in perturbations:
        for g in groups:
            for case in cases:
                ep_dir = out_dir / "cases" / f"{case['case_id']}_{pert}_group_{g}"
                tasks.append({
                    "idx": len(tasks),
                    "html_path": str(html_path),
                    "base_url": args.base_url,
                    "model": args.model,
                    "enable_thinking": args.enable_thinking,
                    "case": case,
                    "group": g,
                    "perturbation": pert,
                    "ep_dir": str(ep_dir),
                    "planner_mode": args.planner,
                    "resume": args.resume,
                })

    ordered: list[dict[str, Any] | None] = [None] * len(tasks)
    done_cnt = 0
    total_cnt = len(tasks)

    def _log(res: dict[str, Any]) -> None:
        nonlocal done_cnt
        done_cnt += 1
        tag = "PASS" if res["judge_success"] else f"FAIL({res['failure_category']})"
        vlm_tot = res["metrics"]["policy_queries"] + res["metrics"]["verifier_queries"]
        print(
            f"[{done_cnt}/{total_cnt}][{res['perturbation']}][{res['group']}][{res['case_id']}] {tag} | "
            f"act={res['metrics']['dispatched_actions']} vlm={vlm_tot} "
            f"ret={res['metrics']['retries']} {res['metrics']['wall_time_s']}s",
            flush=True,
        )

    if args.workers <= 1:
        for t in tasks:
            r = _run_one(t)
            ordered[t["idx"]] = r
            _log(r)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_run_one, t): t["idx"] for t in tasks}
            for fut in as_completed(futs):
                idx = futs[fut]
                r = fut.result()
                ordered[idx] = r
                _log(r)

    all_results = [r for r in ordered if r is not None]
    summary = aggregate_metrics(all_results, groups, perturbations)
    (out_dir / "results_all.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md = format_markdown(cases_data.get("suite_id", "suite"), summary, all_results, groups, perturbations)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
