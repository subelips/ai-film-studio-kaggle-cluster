"""Run with python tests/browser.py in a Playwright environment."""

import json
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

base = "https://subelips.github.io/ai-film-studio-kaggle-cluster/"


def exercise(page, live=False, public=False):
    sent = []
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    if not live:

        def serve(route):
            name = route.request.url.removeprefix(base) or "index.html"
            route.fulfill(path=str(Path("docs") / name))

        page.route(base + "**", serve)

    def api(route):
        path = route.request.url
        obj = {"private": not public, "permissions": {"push": True}}
        if path.endswith(".yml"):
            obj = {"state": "active"}
        elif "/runs?" in path:
            obj = {
                "total_count": 1,
                "workflow_runs": [
                    {
                        "id": 42,
                        "status": "completed",
                        "conclusion": "success",
                        "display_title": "stage_image · 42",
                        "created_at": "2026-12-01T00:00:00Z",
                    }
                ],
            }
        elif "/artifacts?" in path:
            obj = {
                "artifacts": [
                    {"name": "media-42", "id": 12, "workflow_run": {"id": 42}}
                ]
            }
        elif "/git/ref/" in path:
            obj = {"object": {"sha": "abc"}}
        elif "/dispatches" in path:
            body = route.request.post_data_json["inputs"]
            sent.append((body["stage"], json.loads(body["payload_json"])))
            obj = {"workflow_run_id": 13}
        route.fulfill(json=obj, headers={"Access-Control-Allow-Origin": "*"})

    page.route("https://api.github.com/**", api)
    page.set_default_timeout(6000)
    page.goto(base)
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    page.click("#connection")
    page.fill("#pat", "example-in-memory")
    page.check("#save")
    page.fill("#pass", "example password")
    page.click("#settings .go")
    page.wait_for_selector(".online")
    assert "example" not in page.evaluate("JSON.stringify(localStorage)")
    page.reload()
    page.click("#connection")
    page.fill("#pass", "example password")
    page.click("#settings .go")
    page.wait_for_selector(".online")
    page.click("[data-open=stage_image]")
    page.fill("#stage_image textarea", "Núi")
    page.set_input_files(
        "#stage_image input[type=file]",
        {"name": "frame.png", "mimeType": "image/png", "buffer": b"demo"},
    )
    assert page.is_visible("#publicInfo") == public
    if public:
        page.click("#stage_image .go")
        assert not sent
        page.check("#stage_image .publicConsent input")
    page.click("#stage_image .go")
    page.wait_for_selector("#jobs")
    assert sent[0][1]["reference"] == "upload" and sent[0][1]["steps"] == 16
    page.click("#runs button")
    assert page.input_value("[name=keyframe]") == "42"
    assert page.input_value("[name=inference_steps]:checked") == "25"
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    page.fill("#stage_video textarea", "Trôi")
    for steps in (25, 10, 15):
        if steps != 25:
            page.click("[data-open=stage_video]")
            page.click(f'.speeds label:has(input[value="{steps}"])')
        if public:
            page.check("#stage_video .publicConsent input")
        page.click("#stage_video .go")
        page.wait_for_selector("#jobs")
        stage, payload = sent[-1]
        assert stage == "stage_video" and payload["inference_steps"] == steps
        assert (
            payload["seconds"] == 5 and payload["teacache"] and "steps" not in payload
        )
    page.click("[data-open=stage_audio_mux]")
    page.fill("[name=clips]", "12\n34")
    page.locator("#order button").nth(1).click()
    if public:
        page.check("#stage_audio_mux .publicConsent input")
    page.click("#stage_audio_mux .go")
    page.wait_for_selector("#jobs")
    assert sent[-1][1]["clips"] == ["34", "12"]
    page.click("#connection")
    page.click("#forget")
    assert not page.evaluate("localStorage.length")
    assert not errors, errors


if __name__ == "__main__":
    import sys

    with sync_playwright() as p:
        browser = (
            p.webkit.launch()
            if "--webkit" in sys.argv
            else p.chromium.launch(executable_path=shutil.which("chromium"))
        )
        for width, height in [(390, 844), (1366, 900)]:
            for public in (False, True):
                page = browser.new_page(viewport={"width": width, "height": height})
                exercise(page, "--live" in sys.argv, public)
                print(width, "public" if public else "private", "passed")
                page.close()
        browser.close()
