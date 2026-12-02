"""Headless check that OHIF renders the AI DICOM SEG over its source MR.

Opens the OHIF viewer for a study, double-clicks the SEG thumbnail, accepts the
hydration prompt and writes screenshots. Usage:
  python scripts/tools/ohif_screenshot.py STUDY_UID OUT_DIR [OHIF_URL]
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


def main(uid, out, base="http://localhost:3030"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    logs = []
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        pg = b.new_page(viewport={"width": 1600, "height": 1000})
        pg.on("console", lambda m: logs.append(f"{m.type}: {m.text}"[:300]))
        pg.goto(f"{base}/viewer?StudyInstanceUIDs={uid}", wait_until="networkidle", timeout=120000)
        time.sleep(8)
        pg.screenshot(path=str(out / "ohif_1_study.png"))
        skip = pg.get_by_text("Skip all")
        if skip.count():
            skip.first.click()  # dismiss OHIF onboarding tour
            time.sleep(1)
        seg = pg.get_by_text("AI totalsegmentator_mri", exact=False)
        print("AI SEG series found:", seg.count())
        if seg.count():
            seg.first.dblclick()
            time.sleep(6)
            for label in ("Yes", "Load", "OK"):
                btn = pg.get_by_role("button", name=label)
                if btn.count():
                    btn.first.click()
                    print("clicked", label)
                    break
            time.sleep(12)
        pg.mouse.move(900, 500)
        for _ in range(int(sys.argv[4]) if len(sys.argv) > 4 else 45):  # scroll towards liver level
            pg.mouse.wheel(0, 120)
            time.sleep(0.05)
        time.sleep(3)
        pg.screenshot(path=str(out / "ohif_2_seg_overlay.png"))
        body = pg.inner_text("body")
        print("segment names visible:", [n for n in ("liver", "spleen", "kidney_left", "aorta") if n in body])
        b.close()
    (out / "ohif_console.log").write_text("\n".join(logs))


if __name__ == "__main__":
    main(*sys.argv[1:])
