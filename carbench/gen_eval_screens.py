"""Render the fixed 24-page evaluation benchmark screens and visible controls from car_hmi."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

from common import HELDOUT_SCREENS, STAGE_H, STAGE_W

# 24 fixed screens covering all core pages, light & dark modes, and 4 strictly held-out pages.
EVAL_SCREENS: list[tuple[str, str]] = [
    ("home", "S.page='home';"),
    ("dark_home", "S.v.theme=1; S.page='home';"),
    ("climate", "S.page='climate'; S.c.seat.fl=[2,0,0]; S.c.seat.fr=[0,2,0];"),
    ("dark_climate", "S.v.theme=1; S.page='climate'; S.c.seat.fl=[1,0,0]; S.c.seat.fr=[3,0,0];"),
    ("apps", "S.page='apps';"),
    ("music", "S.page='music'; S.m.play=false;"),
    ("dark_music", "S.v.theme=1; S.page='music'; S.m.play=true; S.m.pos=45;"),
    ("nav_idle", "S.page='nav'; S.nav.st='idle';"),
    ("nav_search", "S.page='nav'; S.nav.st='search';"),
    ("nav_route", "S.page='nav'; S.nav.dest=1; S.nav.st='route'; S.nav.opt=0;"),  # HELD-OUT
    ("nav_guide", "S.page='nav'; S.nav.dest=1; S.nav.st='guide';"),
    ("phone_keypad", "S.page='phone'; S.phone.tab='keypad'; S.phone.num='138';"),
    ("phone_contacts", "S.page='phone'; S.phone.tab='contacts';"),
    ("phone_recent", "S.page='phone'; S.phone.tab='recent';"),  # HELD-OUT
    ("phone_bt", "S.page='phone'; S.phone.tab='bt';"),
    ("settings_vehicle_quick", "S.page='settings'; S.set.cat='vehicle'; S.set.sub.vehicle='quick';"),
    ("settings_vehicle_light", "S.page='settings'; S.set.cat='vehicle'; S.set.sub.vehicle='light';"),
    ("settings_vehicle_drive", "S.page='settings'; S.set.cat='vehicle'; S.set.sub.vehicle='drive';"),
    ("settings_adas_assist", "S.page='settings'; S.set.cat='adas'; S.set.sub.adas='assist';"),
    ("settings_display_screen", "S.page='settings'; S.set.cat='display'; S.set.sub.display='screen';"),
    ("dark_settings_display", "S.v.theme=1; S.page='settings'; S.set.cat='display'; S.set.sub.display='screen';"),
    ("settings_sound_volume", "S.page='settings'; S.set.cat='sound'; S.set.sub.sound='volume';"),
    ("settings_assistant_timbre", "S.page='settings'; S.set.cat='assistant'; S.set.sub.assistant='timbre';"),  # HELD-OUT
    ("settings_secure_sentry", "S.page='settings'; S.set.cat='secure'; S.set.sub.secure='sentry';"),  # HELD-OUT
]

VISIBLE_CONTROLS_JS = """
() => {
  const stage = document.getElementById('stage');
  const sr = stage.getBoundingClientRect();
  const scale = sr.width / 1920;
  const out = [];
  const hidden = [];
  for (const el of stage.querySelectorAll('[data-id]')) {
    const q = el.getBoundingClientRect();
    const x = (q.left - sr.left) / scale;
    const y = (q.top - sr.top) / scale;
    const w = q.width / scale;
    const h = q.height / scale;
    if (w < 2 || h < 2 || y + h < 64 || y > 1200) continue;
    const cid = el.dataset.id;
    const name = el.dataset.n || '';
    const cx = q.left + q.width / 2;
    const cy = q.top + q.height / 2;
    let visible = cx >= sr.left && cx <= sr.right && cy >= sr.top && cy <= sr.bottom;
    if (visible) {
      // Check scroll-container clipping
      let cur = el.parentElement;
      while (cur && cur !== stage) {
        const st = getComputedStyle(cur);
        if (st.overflowY === 'auto' || st.overflowY === 'scroll' || st.overflow === 'hidden') {
          const pr = cur.getBoundingClientRect();
          if (cy < pr.top + 2 || cy > pr.bottom - 2 || cx < pr.left + 2 || cx > pr.right - 2) {
            visible = false;
            break;
          }
        }
        cur = cur.parentElement;
      }
    }
    if (visible) {
      const hit = document.elementFromPoint(cx, cy);
      if (!hit || (!el.contains(hit) && !hit.contains(el))) {
        visible = false;
      }
    }
    const row = [cid, name, Math.round(x), Math.round(y), Math.round(w), Math.round(h)];
    out.push(row);
    if (!visible) hidden.push(cid);
  }
  return { controls: out, hidden };
}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", required=True, help="Path to car_hmi/assets/www/index.html")
    ap.add_argument("--out", required=True, help="Output directory for eval screens")
    args = ap.parse_args()

    html_path = Path(args.html).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = []
    hidden_map = {}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        for screen_name, js_setup in EVAL_SCREENS:
            page = browser.new_page(viewport={"width": STAGE_W, "height": STAGE_H}, device_scale_factor=1)
            page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(("file:", "data:", "blob:")) else r.abort())
            page.clock.set_fixed_time("2026-11-27T12:00:00Z")
            page.goto(html_path.as_uri())
            page.wait_for_function("window.hmi !== undefined")
            page.add_style_tag(content="*{transition:none!important;animation:none!important}")
            page.evaluate(f"() => {{ const S = window.hmi.S; {js_setup} window.hmi.render(); }}")
            page.wait_for_timeout(50)

            img_name = f"{screen_name}.png"
            page.screenshot(path=str(out_dir / img_name))
            info = page.evaluate(VISIBLE_CONTROLS_JS)
            meta.append({
                "screen": screen_name,
                "image": img_name,
                "held_out": screen_name in HELDOUT_SCREENS,
                "controls": info["controls"],
            })
            if info["hidden"]:
                hidden_map[screen_name] = info["hidden"]
            page.close()
        browser.close()

    (out_dir / "screens.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "hidden.json").write_text(json.dumps(hidden_map, ensure_ascii=False, indent=2), encoding="utf-8")

    from common import describe, is_icon_only
    seen = set()
    n_total = n_icon = n_climate = n_heldout = 0
    for s in meta:
        theme = "dark" if s["screen"].startswith("dark_") else "light"
        hid = set(hidden_map.get(s["screen"], []))
        for cid, n, *_ in s["controls"]:
            d = describe(cid, n)
            if not d or (theme, cid) in seen or cid in hid:
                continue
            seen.add((theme, cid))
            n_total += 1
            if is_icon_only(cid, n):
                n_icon += 1
            if "climate" in s["screen"]:
                n_climate += 1
            if s["held_out"]:
                n_heldout += 1
    print(f"Rendered {len(meta)} eval screens -> {out_dir}")
    print(f"Unique visible targets: total={n_total}, icon_only={n_icon}, text={n_total - n_icon}, climate={n_climate}, held_out={n_heldout}")


if __name__ == "__main__":
    main()
