"""Unit tests for MiniMax H3 + pi-H3 integration."""

import json
import zipfile
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest

from studio import minimax_h3, runner, spec


def _rid():
    return str(uuid4())


def test_parse_single_t2v_defaults():
    rid = _rid()
    data = spec.parse(
        "stage_video",
        json.dumps({"request_id": rid, "prompt": "A misty harbor at dawn"}),
    )
    assert data["model"] == spec.H3_MODEL
    assert data["mode"] == "single"
    assert data["resolution"] == "480p"
    assert data["ratio"] == "16:9"
    assert data["frames"] == 124
    assert data["steps"] == 2
    assert data["attention"] == "int8"
    assert data["sources"] == []
    assert spec.job_node(data) == spec.H3


def test_parse_single_fl2v_with_first_and_last_frame():
    rid = _rid()
    data = spec.parse(
        "stage_video",
        json.dumps(
            {
                "request_id": rid,
                "prompt": "Smooth camera push in",
                "first_frame": "upload",
                "last_frame": "123456789",
                "sound": "Ocean waves",
                "music": "Soft piano",
                "resolution": "480p",
                "ratio": "9:16",
                "frames": 175,
                "steps": 4,
                "attention": "exact",
            }
        ),
    )
    assert data["first_frame_idx"] == 0
    assert data["last_frame_idx"] == 1
    assert data["sources"] == ["upload", "123456789"]
    assert data["sound"] == "Ocean waves"
    assert data["music"] == "Soft piano"


def test_parse_rejects_duplicate_upload():
    with pytest.raises(ValueError, match="Only one uploaded image"):
        spec.parse(
            "stage_video",
            json.dumps(
                {
                    "request_id": _rid(),
                    "prompt": "Test",
                    "first_frame": "upload",
                    "last_frame": "upload",
                }
            ),
        )


def test_parse_rejects_over_budget_resolution_duration():
    with pytest.raises(ValueError, match="memory budget"):
        spec.parse(
            "stage_video",
            json.dumps(
                {
                    "request_id": _rid(),
                    "prompt": "Long 720p video",
                    "resolution": "720p",
                    "ratio": "16:9",
                    "frames": 226,
                }
            ),
        )


def test_parse_story_mode_auto_and_manual_scenes():
    auto = spec.parse(
        "stage_video",
        json.dumps(
            {
                "request_id": _rid(),
                "mode": "story",
                "prompt": "A girl and a dragon save their village",
                "scene_count": 3,
                "language": "Vietnamese",
                "frames": 277,
            }
        ),
    )
    assert auto["mode"] == "story"
    assert auto["scene_count"] == 3
    assert auto["language"] == "Vietnamese"

    manual = spec.parse(
        "stage_video",
        json.dumps(
            {
                "request_id": _rid(),
                "mode": "story",
                "prompt": "Dragon story",
                "scenes": ["Scene 1", "Scene 2"],
                "style": "Anime style",
                "frames": 175,
            }
        ),
    )
    assert manual["scenes"] == ["Scene 1", "Scene 2"]
    assert manual["scene_count"] == 2
    assert manual["style"] == "Anime style"


def test_parse_rejects_last_frame_in_story_mode():
    with pytest.raises(ValueError, match="last_frame"):
        spec.parse(
            "stage_video",
            json.dumps(
                {
                    "request_id": _rid(),
                    "mode": "story",
                    "prompt": "Story",
                    "last_frame": "123456",
                }
            ),
        )


def test_parse_rejects_legacy_motion_models():
    with pytest.raises(ValueError, match="Invalid video model"):
        spec.parse(
            "stage_video",
            json.dumps(
                {
                    "request_id": _rid(),
                    "model": "framepack-f1",
                    "prompt": "Old model",
                }
            ),
        )


def test_prompt_and_graph_builder():
    p = minimax_h3.normalize_prompt("A cat jumps", sound="Soft thud", music="Playful")
    assert "integrated_multimodal_description:" in p
    assert "overall_soundscape: Soft thud" in p
    assert "non_diegetic_music: Playful" in p

    graph = minimax_h3.build_graph(
        p,
        864,
        480,
        124,
        2,
        42,
        first="first.png",
        last="last.png",
        attention="int8",
    )
    assert graph["adapter"]["inputs"]["adapter_name"] == minimax_h3.ADAPTERS[2]
    assert graph["engine"]["class_type"] == "TBA H3 Engine"
    assert graph["sigmas"]["inputs"]["max_raw_t"] == 0.93
    assert graph["cond"]["inputs"]["first_frame"] == ["first", 0]
    assert graph["cond"]["inputs"]["last_frame"] == ["last", 0]
    assert graph["aguard"]["class_type"] == "TBA Audio Guard"
    assert graph["save"]["class_type"] == "TBA Fast Save Video"


def test_build_kernel_includes_h3_modules(tmp_path):
    runner.build_kernel(tmp_path, spec.H3, "owner/media-input-123")
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert (spec.H3.dataset in meta["dataset_sources"]) == (not spec.H3_DIRECT)
    run_py = (tmp_path / "run.py").read_text()
    # Extract base64 zip payload and verify H3 modules are bundled.
    import ast, base64

    marker = "base64.b64decode("
    start = run_py.index(marker) + len(marker)
    end = run_py.index("))", start)
    raw = base64.b64decode(ast.literal_eval(run_py[start:end]))
    with zipfile.ZipFile(BytesIO(raw)) as z:
        names = set(z.namelist())
    assert "studio/minimax_h3.py" in names
    assert "studio/h3_nodes/thebuildai_h3_engine.py" in names
    assert "studio/h3_nodes/thebuildai_h3_fp16.py" in names
    assert "studio/h3_nodes/thebuildai_story_writer.py" in names


def test_kernel_slugs_avoid_sensitive_words():
    for node in (spec.A, spec.B, spec.H3):
        slug = node.kernel.lower()
        assert "stage" not in slug
        assert "pipeline" not in slug


def test_install_custom_nodes_from_zip(tmp_path):
    """Verify h3_nodes extraction works when studio is loaded from studio.zip."""
    import ast, base64, subprocess, sys

    runner.build_kernel(tmp_path, spec.H3, "owner/media-input-zip")
    run_py = (tmp_path / "run.py").read_text()
    marker = "base64.b64decode("
    start = run_py.index(marker) + len(marker)
    end = run_py.index("))", start)
    zip_path = tmp_path / "studio.zip"
    zip_path.write_bytes(base64.b64decode(ast.literal_eval(run_py[start:end])))

    comfy_home = tmp_path / "comfy"
    assets_dir = tmp_path / "assets"
    code = (
        f"import sys, types; from pathlib import Path; "
        f"sys.path.insert(0, {str(zip_path)!r}); "
        f"sys.modules['requests'] = types.ModuleType('requests'); "
        f"pil = types.ModuleType('PIL'); pil.Image = None; pil.ImageOps = None; "
        f"sys.modules['PIL'] = pil; "
        f"from studio.minimax_h3 import _install_custom_nodes; "
        f"_install_custom_nodes(Path({str(comfy_home)!r}), Path({str(assets_dir)!r}))"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    for name in ("thebuildai_h3_engine", "thebuildai_h3_fp16", "thebuildai_story_writer"):
        target = comfy_home / "custom_nodes" / name / "__init__.py"
        assert target.exists() and target.stat().st_size > 1000
    assert (
        comfy_home / "custom_nodes" / "thebuildai_story_writer" / "writer_config.json"
    ).exists()


def test_story_auto_scene_detection_and_up_to_12_scenes():
    # Explicit Vietnamese scene count
    p_vi = spec.parse(
        "stage_video",
        json.dumps(
            {
                "request_id": _rid(),
                "mode": "story",
                "prompt": "Câu chuyện 6 cảnh về mèo cam ở Hội An",
                "scene_count": "auto",
                "frames": 175,
            }
        ),
    )
    assert p_vi["scene_count"] == 6
    assert p_vi["auto_scenes"] is True

    # Explicit English scene count
    p_en = spec.parse(
        "stage_video",
        json.dumps(
            {
                "request_id": _rid(),
                "mode": "story",
                "prompt": "Make an 8-scene anime adventure",
                "frames": 175,
            }
        ),
    )
    assert p_en["scene_count"] == 8
    assert p_en["auto_scenes"] is True

    # Total duration hint (60s / 7.3s ~= 8 scenes)
    p_dur = spec.parse(
        "stage_video",
        json.dumps(
            {
                "request_id": _rid(),
                "mode": "story",
                "prompt": "Video kể chuyện khoảng 60 giây",
                "frames": 175,
            }
        ),
    )
    assert p_dur["scene_count"] == 8

    # Clamped at max 30 scenes
    assert spec.detect_scene_count("40 cảnh hành động", frames=175) == 30
    assert spec.detect_scene_count("1 cảnh duy nhất", frames=175) == 2

    # Manual list up to 30 scenes allowed
    p_man = spec.parse(
        "stage_video",
        json.dumps(
            {
                "request_id": _rid(),
                "mode": "story",
                "prompt": "Long story",
                "scenes": [f"Scene {i}" for i in range(1, 31)],
                "frames": 175,
            }
        ),
    )
    assert p_man["scene_count"] == 30
    assert p_man["auto_scenes"] is False

    # Reject > 30 manual scenes
    with pytest.raises(ValueError, match="2–30 scenes"):
        spec.parse(
            "stage_video",
            json.dumps(
                {
                    "request_id": _rid(),
                    "mode": "story",
                    "prompt": "Too long",
                    "scenes": [f"Scene {i}" for i in range(1, 32)],
                    "frames": 175,
                }
            ),
        )


def test_extend_video_validation():
    p_single = spec.parse(
        "stage_video",
        json.dumps(
            {
                "request_id": _rid(),
                "mode": "single",
                "prompt": "Continue sailing into the sunset",
                "extend_video": "51248852438",
                "frames": 124,
            }
        ),
    )
    assert p_single["extend_video_idx"] == 0
    assert p_single["sources"] == ["51248852438"]

    p_story = spec.parse(
        "stage_video",
        json.dumps(
            {
                "request_id": _rid(),
                "mode": "story",
                "prompt": "Tiếp tục câu chuyện với 6 cảnh mới",
                "extend_video": "51248852438",
                "frames": 175,
            }
        ),
    )
    assert p_story["extend_video_idx"] == 0
    assert p_story["scene_count"] == 6
    assert p_story["auto_scenes"] is True

    with pytest.raises(ValueError, match="Cannot combine extend_video with first_frame"):
        spec.parse(
            "stage_video",
            json.dumps(
                {
                    "request_id": _rid(),
                    "mode": "single",
                    "prompt": "Bad combo",
                    "extend_video": "51248852438",
                    "first_frame": "123456789",
                }
            ),
        )
