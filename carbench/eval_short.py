"""Short-task single-step grounding benchmark on the fixed 24-page car HMI eval set.

Evaluates clean and simulated wrist-camera conditions against an OpenAI-compatible vLLM server,
reporting overall, pure-icon, text, climate, dark-mode, and held-out page accuracy.
"""
from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures as cf
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

from common import (
    FEED,
    STAGE_H,
    STAGE_W,
    camera_degrade_eval,
    describe,
    inside,
    is_icon_only,
)
from mai_protocol import build_action_messages, parse_action


def load_targets(screens_dir: Path) -> list[dict[str, Any]]:
    meta = json.loads((screens_dir / "screens.json").read_text(encoding="utf-8"))
    hp = screens_dir / "hidden.json"
    hidden = json.loads(hp.read_text(encoding="utf-8")) if hp.exists() else {}
    seen: set[tuple[str, str]] = set()
    targets: list[dict[str, Any]] = []
    for s in meta:
        theme = "dark" if s["screen"].startswith("dark_") else "light"
        hid = set(hidden.get(s["screen"], []))
        boxes = collections.defaultdict(list)
        for cid, n, x, y, w, h in s["controls"]:
            if cid in hid:
                continue
            d = describe(cid, n)
            if d:
                boxes[d].append([x, y, w, h])
        for cid, n, x, y, w, h in s["controls"]:
            d = describe(cid, n)
            if not d or (theme, cid) in seen or cid in hid:
                continue
            seen.add((theme, cid))
            targets.append({
                "screen": s["screen"],
                "image": s["image"],
                "held_out": bool(s.get("held_out", False)),
                "theme": theme,
                "id": cid,
                "name": n,
                "desc": d,
                "icon_only": is_icon_only(cid, n),
                "box": [x, y, w, h],
                "ok_boxes": boxes[d],
                "controls": s["controls"],
            })
    return targets


def prepare_images(screens_dir: Path, out_dir: Path, names: set[str]) -> dict[tuple[str, str], str]:
    paths: dict[tuple[str, str], str] = {}
    for i, name in enumerate(sorted(names)):
        img = cv2.imread(str(screens_dir / name))
        clean = cv2.resize(img, FEED, interpolation=cv2.INTER_AREA)
        cam = camera_degrade_eval(img, seed=i)
        for cond, pic in (("clean", clean), ("camera", cam)):
            p = out_dir / "pics" / cond / name
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists():
                cv2.imwrite(str(p), pic)
            paths[(cond, name)] = str(p)
    return paths


def eval_one(
    base_url: str,
    model_name: str,
    t: dict[str, Any],
    cond: str,
    image_path: str,
    enable_thinking: bool,
) -> dict[str, Any]:
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    img_url = "data:image/png;base64," + b64
    instr = f"点击{t['desc']}"
    msgs = build_action_messages(img_url, instr, for_openai_api=True)
    body: dict[str, Any] = {
        "model": model_name,
        "messages": msgs,
        "temperature": 0.0,
        "max_tokens": 512 if enable_thinking else 160,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }

    t0 = time.monotonic()
    raw_out = ""
    parsed = None
    for attempt in range(3):
        try:
            with requests.Session() as sess:
                sess.trust_env = False
                rep = sess.post(base_url.rstrip("/") + "/chat/completions", json=body, timeout=120)
            rep.raise_for_status()
            msg = rep.json()["choices"][0]["message"]
            raw_out = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
            parsed = parse_action(raw_out)
            if parsed and parsed.get("coordinate"):
                break
        except Exception as exc:
            raw_out = f"ERROR: {exc}"
            time.sleep(1.5)

    secs = round(time.monotonic() - t0, 3)
    row: dict[str, Any] = {
        "screen": t["screen"],
        "held_out": t["held_out"],
        "theme": t["theme"],
        "id": t["id"],
        "name": t["name"],
        "desc": t["desc"],
        "icon_only": t["icon_only"],
        "cond": cond,
        "box": t["box"],
        "secs": secs,
        "output": raw_out,
        "parsed": parsed,
    }
    if not parsed or not parsed.get("coordinate"):
        row.update(hit=False, px=None, py=None, landed=None)
        return row

    cx, cy = parsed["coordinate"]
    # Support both 0-1000 normalized and accidental 0-1 normalized coords safely
    if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0:
        px, py = cx * STAGE_W, cy * STAGE_H
    else:
        px, py = cx / 1000.0 * STAGE_W, cy / 1000.0 * STAGE_H

    hit = any(inside(px, py, b) for b in t["ok_boxes"])
    under = [c for c in t["controls"] if inside(px, py, c[2:])]
    landed = min(under, key=lambda c: c[4] * c[5])[1] if under else ""
    row.update(hit=hit, px=round(px), py=round(py), landed=landed)
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def stat(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        h = sum(1 for r in sub if r["hit"])
        return {
            "hits": h,
            "total": n,
            "acc_pct": round(100.0 * h / n, 2) if n else 0.0,
            "mean_s": round(float(np.mean([r["secs"] for r in sub])), 3) if n else 0.0,
        }

    out: dict[str, Any] = {}
    for cond in ("clean", "camera"):
        rs = [r for r in rows if r["cond"] == cond]
        if not rs:
            continue
        out[cond] = {
            "all": stat(rs),
            "icon_only": stat([r for r in rs if r["icon_only"]]),
            "text": stat([r for r in rs if not r["icon_only"]]),
            "climate": stat([r for r in rs if "climate" in r["screen"]]),
            "dark": stat([r for r in rs if r["theme"] == "dark"]),
            "held_out": stat([r for r in rs if r["held_out"]]),
        }
    out["combined"] = stat(rows)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screens-dir", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="mai-gym-9b")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conds", default="clean,camera")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--enable-thinking", action="store_true")
    args = ap.parse_args()

    screens_dir = Path(args.screens_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = load_targets(screens_dir)
    if args.limit > 0:
        targets = targets[: args.limit]
    pics = prepare_images(screens_dir, out_dir, {t["image"] for t in targets})
    jobs = [(t, c) for c in args.conds.split(",") for t in targets]

    t0 = time.monotonic()
    rows: list[dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(eval_one, args.base_url, args.model, t, c, pics[(c, t["image"])], args.enable_thinking)
            for t, c in jobs
        ]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            rows.append(fut.result())
            if i % 50 == 0 or i == len(jobs):
                print(f"[{args.label}] {i}/{len(jobs)} done in {time.monotonic() - t0:.1f}s", flush=True)

    rows.sort(key=lambda r: (r["cond"], r["screen"], r["id"]))
    jsonl_path = out_dir / f"{args.label}.jsonl"
    jsonl_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    summary = summarize(rows)
    summary_path = out_dir / f"{args.label}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== SUMMARY [{args.label}] ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
