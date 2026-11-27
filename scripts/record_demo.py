"""
Record the LeaseLooker demo video with Playwright, then edit it with ffmpeg.

Everything on screen is a real UI action against the running app: the answer
comes from the local Ollama model, nothing is injected or mocked.

Before running:
    ollama serve                      # with llama3.1:8b and nomic-embed-text pulled
    streamlit run app.py --server.headless true --server.port 8501
    pip install playwright && python -m playwright install chromium

Usage:
    python scripts/record_demo.py              # record, then edit
    python scripts/record_demo.py --edit-only  # re-edit the last recording

Output:
    demo_out/raw.webm, demo_out/timestamps.json   (not committed)
    assets/leaselooker-demo.mp4, assets/leaselooker-demo.gif

Two edits are made, and nothing is sped up:
  - the blank frames before the app finishes loading are trimmed from the start
  - the wait between "question submitted" and "answer appeared" is shortened
    to about 1.5 seconds
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "demo_out"
ASSETS = ROOT / "assets"
APP_URL = "http://localhost:8501"
LEASE = ROOT / "data" / "Lease1.pdf"
QUESTION_ID = "L1-07"
VIEWPORT = {"width": 1280, "height": 800}

LEAD_IN = 0.2             # seconds kept before the app has finished loading
KEEP_AFTER_SUBMIT = 1.0   # seconds of spinner kept after the question is submitted
KEEP_BEFORE_ANSWER = 0.5  # seconds kept just before the answer appears
GIF_MAX_BYTES = 8 * 1024 * 1024


def record() -> None:
    from playwright.sync_api import sync_playwright

    question = next(
        q["question"]
        for q in json.loads((ROOT / "eval" / "qa_set.json").read_text())
        if q["id"] == QUESTION_ID
    )
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()

    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(
            viewport=VIEWPORT,
            record_video_dir=str(OUT),
            record_video_size=VIEWPORT,
        )
        page = context.new_page()
        t0 = time.monotonic()  # the video starts when the page is created
        stamps = {}

        def mark(name: str) -> None:
            stamps[name] = round(time.monotonic() - t0, 2)
            print(f"[{stamps[name]:7.2f}s] {name}", flush=True)

        page.goto(APP_URL)
        page.get_by_test_id("stRadio").wait_for(timeout=60_000)
        mark("app loaded")
        page.wait_for_timeout(1200)

        # Pick the Ollama provider
        page.get_by_test_id("stRadio").get_by_text("Ollama (local, free)").click()
        mark("provider picked")
        page.wait_for_timeout(800)

        # Upload the lease and process it
        page.locator('[data-testid="stFileUploader"] input[type="file"]').set_input_files(str(LEASE))
        page.get_by_role("button", name="Process Lease").wait_for(timeout=30_000)
        mark("lease uploaded")
        page.wait_for_timeout(800)
        page.get_by_role("button", name="Process Lease").click()
        mark("process clicked")
        page.get_by_text("Lease processed", exact=False).first.wait_for(timeout=300_000)
        mark("lease processed")
        page.wait_for_timeout(1200)

        # Ask the question
        box = page.get_by_label("Type your question:")
        box.click()
        box.press_sequentially(question, delay=35)
        box.press("Enter")
        page.wait_for_timeout(700)
        page.get_by_role("button", name="Ask", exact=False).first.click()
        mark("question submitted")

        # Wait for the real answer from the model
        page.get_by_role("heading", name="Answer", exact=False).first.wait_for(timeout=300_000)
        mark("answer appeared")
        page.wait_for_timeout(2500)

        # Show the first source with its page citation
        first_source = page.locator('[data-testid="stExpander"]').first
        first_source.scroll_into_view_if_needed()
        summary = first_source.locator("summary")
        if first_source.locator("details").get_attribute("open") is None:
            summary.click()  # expand it if the app left it collapsed
        summary.hover()
        mark("source visible")
        stamps["first_source_title"] = summary.inner_text().strip()
        stamps["answer_text"] = page.locator('[data-testid="stMain"] [data-testid="stAlert"]').first.inner_text().strip()
        page.wait_for_timeout(3000)
        mark("end")

        video = page.video
        context.close()
        browser.close()
        shutil.move(video.path(), OUT / "raw.webm")

    stamps["question_id"] = QUESTION_ID
    stamps["question"] = question
    (OUT / "timestamps.json").write_text(json.dumps(stamps, indent=2))
    print(f"Answer shown: {stamps['answer_text']}")
    print(f"First source: {stamps['first_source_title']}")


def run(cmd: list) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def edit() -> None:
    stamps = json.loads((OUT / "timestamps.json").read_text())
    raw = OUT / "raw.webm"
    start = max(0.0, stamps["app loaded"] - LEAD_IN)
    cut_from = stamps["question submitted"] + KEEP_AFTER_SUBMIT
    cut_to = stamps["answer appeared"] - KEEP_BEFORE_ANSWER
    ASSETS.mkdir(exist_ok=True)
    mp4 = ASSETS / "leaselooker-demo.mp4"
    gif = ASSETS / "leaselooker-demo.gif"

    if cut_to > cut_from:
        graph = (
            f"[0:v]trim=start={start}:end={cut_from},setpts=PTS-STARTPTS[a];"
            f"[0:v]trim=start={cut_to},setpts=PTS-STARTPTS[b];"
            "[a][b]concat=n=2:v=1:a=0,fps=30,format=yuv420p[v]"
        )
        print(f"Cutting {cut_to - cut_from:.1f}s of waiting ({cut_from:.2f}s to {cut_to:.2f}s)")
    else:  # the answer arrived fast enough that there is nothing to cut
        graph = f"[0:v]trim=start={start},setpts=PTS-STARTPTS,fps=30,format=yuv420p[v]"
        print("Wait was already short; no cut made")

    run([
        "ffmpeg", "-y", "-i", str(raw), "-filter_complex", graph, "-map", "[v]",
        "-c:v", "libx264", "-profile:v", "high", "-preset", "veryfast", "-crf", "26",
        "-an", "-movflags", "+faststart", str(mp4),
    ])

    for width, fps in ((960, 12), (800, 10)):
        palette = OUT / "palette.png"
        scale = f"fps={fps},scale={width}:-1:flags=lanczos"
        run(["ffmpeg", "-y", "-i", str(mp4), "-vf", f"{scale},palettegen=stats_mode=diff", str(palette)])
        run([
            "ffmpeg", "-y", "-i", str(mp4), "-i", str(palette), "-lavfi",
            f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", str(gif),
        ])
        if gif.stat().st_size <= GIF_MAX_BYTES:
            break
        print(f"GIF at {width}px/{fps}fps is {gif.stat().st_size / 1e6:.1f} MB, retrying smaller")

    for f in (mp4, gif):
        print(f"{f.relative_to(ROOT)}: {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record and edit the LeaseLooker demo")
    parser.add_argument("--edit-only", action="store_true", help="re-edit demo_out/raw.webm")
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg is required: brew install ffmpeg")
    if not args.edit_only:
        record()
    edit()
