import io
import json
import math
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from safetensors.torch import load_file, save

from scripts.bundle import Reader
from scripts.quantize_fp8_shards import convert
from studio import delivery, inputs, runner
from studio.media import compact, duration, ff, movie, mux
from studio.spec import H3, H3_MODEL, A, B, parse


def request(stage="stage_image", **kwargs):
    return parse(stage, json.dumps(dict(request_id=str(uuid4()), **kwargs)))


def test_defaults():
    p = request(prompt="cảnh biển")
    assert (p["guidance_scale"], p["steps"], p["realism_lora_scale"]) == (2.5, 16, 0.85)
    v = request("stage_video", first_frame="87", prompt="v", frames=124)
    assert v["model"] == H3_MODEL and v["steps"] == 2 and v["attention"] == "int8"
    assert request("stage_audio_mux", clips=["1", "2", "1"])["sources"] == [
        "1",
        "2",
        "1",
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"steps": 12.5},
        {"steps": True},
        {"ratio": "2:3"},
        {"prompt": " "},
        {"guidance_scale": float("nan")},
        {"account": "abc"},
        {"reference": "file:///tmp/file"},
    ],
)
def test_bad_request(change):
    with pytest.raises(ValueError):
        request(**({"prompt": "a"} | change))


@pytest.mark.parametrize("frames", [100, 500, "124"])
def test_timing(frames):
    with pytest.raises(ValueError):
        request("stage_video", first_frame="21", prompt="walk", frames=frames)


@pytest.mark.parametrize("steps", [2, 4, None])
def test_video_steps(steps):
    opts = {} if steps is None else {"steps": steps}
    p = request("stage_video", first_frame="21", prompt="walk", **opts)
    assert p["steps"] == (steps or 2)
    assert p["frames"] == 124 and p["mode"] == "single"


@pytest.mark.parametrize("steps", [1, 3, 8, 2.0, "2", True, None])
def test_invalid_video_steps(steps):
    with pytest.raises(ValueError, match="video steps"):
        request("stage_video", first_frame="21", prompt="walk", steps=steps)


def test_link(tmp_path):
    with pytest.raises(ValueError, match="public"):
        inputs.download("https://127.0.0.1/video", tmp_path / "movie", 100)


def test_input(tmp_path, monkeypatch):
    data = request(prompt="x", reference="upload")
    raw = io.BytesIO()
    Image.new("RGB", (5, 8), "white").save(raw, format="JPEG")
    monkeypatch.setattr(
        inputs,
        "github",
        lambda path: SimpleNamespace(
            json=lambda: {
                "size": raw.tell(),
                "sha": "abc",
                "content": inputs.base64.b64encode(raw.getvalue()),
            }
        ),
    )
    inputs.prepare(data, tmp_path)
    assert (tmp_path / "frame.png").read_bytes().startswith(b"\x89PNG")
    assert json.loads((tmp_path / "job.json").read_text())["inputs"] == ["frame.png"]


def test_loader(tmp_path):
    x = torch.linspace(-1, 1, 1024, dtype=torch.bfloat16).reshape(32, 32)
    key = "transformer_blocks.0.attn.weight"
    source = save({key: x, "other": torch.ones(3)})
    idx = {"metadata": {"total_size": 0}, "weight_map": {}}
    result = list(convert(Reader(io.BytesIO(source)), tmp_path, 0, idx, limit=256))
    table = load_file(tmp_path / idx["weight_map"][key])
    assert table[key].dtype == torch.float8_e4m3fn and len(result) == 2
    assert (x.float() - table[key].float() * table[key + ".scale"]).abs().max() < 0.04
    assert (
        load_file(tmp_path / idx["weight_map"]["other"])["other"].dtype == torch.float16
    )
    with pytest.raises(EOFError):
        list(
            convert(
                io.BytesIO(source[:-1]),
                tmp_path,
                1,
                {"metadata": {"total_size": 0}, "weight_map": {}},
            )
        )


def test_workflow():
    paths = Path(".github/workflows")
    data = {f.stem: yaml.safe_load(f.read_text()) for f in paths.glob("*.yml")}
    media = data["run_media_job"]
    assert media["concurrency"] == data["prepare_assets_bundle"]["concurrency"]
    assert media["concurrency"] == {
        "group": "media-batches",
        "cancel-in-progress": False,
        "queue": "max",
    }
    assert media["jobs"]["resume"]["needs"] == "watch"


def test_slot(monkeypatch):
    calls = []

    def inspect(node, version=None):
        calls.append((node.number, version))
        return "running" if node == B else "complete"

    monkeypatch.setattr(runner, "inspect", inspect)
    with pytest.raises(TimeoutError):
        runner.wait_for_slot({"active": None}, None, 0)
    assert calls == [(2, None), (2, None)]
    with pytest.raises(ValueError, match="Uncertain"):
        runner.wait_for_slot({"active": "old", "jobs": {"old": {}}}, None, 0)
    with pytest.raises(TimeoutError):
        runner.wait_for_slot(
            {"active": "old", "jobs": {"old": {"stage": "stage_video", "version": 6}}},
            None,
            0,
        )
    assert calls[-1] == (2, 6)


@pytest.mark.parametrize(
    "stage,expected",
    [
        ("stage_image", A),
        ("stage_video", H3),
        ("stage_audio_mux", A),
    ],
)
def test_submit_once(stage, expected, monkeypatch):
    state = {"active": None, "jobs": {}}
    submitted = []

    @contextmanager
    def client(node):
        class Api:
            def kernels_push(self, root, timeout):
                meta = json.loads((Path(root) / "kernel-metadata.json").read_text())
                compile((Path(root) / "run.py").read_text(), "run.py", "exec")
                if expected == H3 and runner.H3_DIRECT:
                    assert meta["dataset_sources"] == [expected.owner + "/media-input-abc"]
                else:
                    assert meta["dataset_sources"][0] == expected.dataset
                assert meta["id"] == expected.slug and meta["is_private"]
                assert state["active"] and not state["jobs"][state["active"]].get(
                    "version"
                )
                submitted.append(node)
                return SimpleNamespace(error="", version_number=5)

            def dataset_list_files(self, *args, **kwargs):
                assert args[0] == expected.dataset
                return SimpleNamespace(
                    files=[
                        SimpleNamespace(name="assets.json"),
                        SimpleNamespace(
                            name="h3--diffusion_models--minimax_h3_fl2va_pruned_int8_convrot.safetensors"
                        ),
                    ]
                )

        yield Api()

    monkeypatch.setattr(runner, "client", client)
    monkeypatch.setattr(runner, "inspect", lambda node: "absent")
    monkeypatch.setattr(runner, "read_state", lambda: (state, None))
    monkeypatch.setattr(runner, "save", lambda *a: None)
    monkeypatch.setattr(runner, "prepare", lambda p, d: p.update(inputs=[]))
    monkeypatch.setattr(runner, "ready", lambda *a: None)
    monkeypatch.setattr(
        runner, "publish", lambda *a: expected.owner + "/media-input-abc"
    )
    p = {"stage": stage, "run": "5", "request_id": str(uuid4()), "sources": []}
    if expected == H3:
        p["model"] = H3_MODEL
    runner.submit(p)
    runner.submit(p)
    with pytest.raises(ValueError, match="Duplicate"):
        runner.submit(p | {"run": "6"})
    assert submitted == [expected]


def test_delivery(tmp_path, monkeypatch):
    sent = []
    path = tmp_path / "motion.mp4"
    with path.open("wb") as f:
        f.truncate(50_000_000)
    (tmp_path / "result.json").write_text(
        json.dumps({"stage": "stage_video", "run": "2", "sha256": inputs.digest(path)})
    )
    monkeypatch.setattr(delivery, "compact", lambda a, b: b)
    monkeypatch.setattr(
        delivery, "send", lambda msg, path: sent.append((msg, path.name))
    )
    delivery.deliver(tmp_path, "private-link")
    assert "private-link" in sent[0][0] and sent[0][1] == "preview.mp4"


def test_ducking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i, size in enumerate(("128x96", "96x128")):
        ff(
            "-f",
            "lavfi",
            "-i",
            f"color=c=blue:s={size}:r=30:d=1",
            "-c:v",
            "libx264",
            f"{i}.mp4",
        )
    assert movie(["0.mp4"]) == Path("0.mp4")
    video = movie(["0.mp4", "1.mp4"])
    assert duration(video) == pytest.approx(2, abs=0.03)
    for name, hz, n in (("bed", 400, 2), ("speech", 1000, 1), ("long", 600, 3)):
        ff("-f", "lavfi", "-i", f"sine=f={hz}:r=48000:d={n}", name + ".wav")
    with pytest.raises(ValueError, match="exceeds"):
        mux(video, "bed.wav", "long.wav", "bad.mp4")
    ff("-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=1", "silent.wav")
    with pytest.raises(ValueError, match="Invalid speech samples"):
        mux(video, "bed.wav", "silent.wav", "bad.mp4")
    mux(video, "bed.wav", "speech.wav", "film.mp4")
    audio = np.frombuffer(
        subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                "film.mp4",
                "-ac",
                "1",
                "-ar",
                "48000",
                "-f",
                "f32le",
                "-",
            ]
        ),
        dtype="<f4",
    )

    def amplitude(offset):
        return abs(np.fft.rfft(audio[offset : offset + 24000])[200])

    assert 20 * math.log10(amplitude(12000) / amplitude(60000)) == pytest.approx(
        -12, abs=0.6
    )
    mux(video, "bed.wav", None, "no-speech.mp4")
    assert compact(Path("film.mp4"), Path("small.mp4"), 100000) == Path("small.mp4")


def test_diagnostic(tmp_path):
    job = request(diagnostic=True)
    assert job["sources"] == [] and job["diagnostic"] and job["stage"] == "stage_image"
    runner.build_kernel(tmp_path, A, A.owner + "/media-input-sample", True)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == [A.owner + "/media-input-sample"]
    assert meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"]
    with pytest.raises(ValueError):
        request("stage_video", diagnostic=True)
    with pytest.raises(ValueError):
        request(diagnostic=True, prompt="unrelated")


def test_dispatch_inputs_stay_out_of_step_environment():
    for name in ("run_media_job", "collect"):
        source = Path(".github/workflows", name + ".yml").read_text()
        assert "inputs.payload_json" not in source


def test_first_submission_checks_complete_owner_list():
    from requests import HTTPError, Response

    from studio.kaggle_io import status

    class Account:
        def __init__(self):
            self.config_values = {"username": A.owner}

        exists = False

        def kernels_status(self, slug):
            response = Response()
            response.status_code = 403
            try:
                raise HTTPError(response=response)
            except HTTPError:
                raise ValueError("Cannot access kernel")

        def kernels_list_with_response(self, mine, page_size, page_token):
            assert mine
            if not page_token:
                return SimpleNamespace(kernels=[], next_page_token="next")
            items = [SimpleNamespace(ref=A.slug, slug=A.kernel)] if self.exists else []
            return SimpleNamespace(kernels=items, next_page_token="")

    api = Account()
    assert status(api, A.slug, initial=True) == "absent"
    with pytest.raises(ValueError):
        status(api, A.slug + "/1")
    api.exists = True
    with pytest.raises(ValueError):
        status(api, A.slug, initial=True)
    with pytest.raises(ValueError):
        status(api, B.slug, initial=True)


def test_new_dataset_visibility(monkeypatch):
    from requests import HTTPError, Response

    from studio import kaggle_io

    resp = Response()
    resp.status_code = 403
    answers = iter([403, 403, "ready"])

    def check(ref):
        state = next(answers)
        if state == 403:
            raise HTTPError(response=resp)
        return state

    monkeypatch.setattr(kaggle_io.time, "sleep", lambda _: None)
    api = SimpleNamespace(dataset_status=check)
    with pytest.raises(HTTPError):
        kaggle_io.ready(api, A.dataset)
    kaggle_io.ready(api, "media-input-run", created=True)


def test_dataset_numeric_id_and_canonical_url():
    from studio.kaggle_io import canonical_dataset

    reply = SimpleNamespace(
        ref="31233", url=f"https://www.kaggle.com/datasets/{A.owner}/media-input-7"
    )
    assert canonical_dataset(A, "media-input-7", reply) == A.owner + "/media-input-7"
    with pytest.raises(ValueError):
        canonical_dataset(B, "media-input-7", reply)


@pytest.mark.parametrize(
    "identity,flag,removed",
    [("20", True, True), ("21", True, False), ("20", False, False)],
)
def test_removes_only_explicit_failed_samples(monkeypatch, identity, flag, removed):
    from scripts import check_inputs

    item = SimpleNamespace(
        ref=A.owner + "/media-input-20",
        is_private=True,
        title="Media Input 20",
        total_bytes=256,
        current_version_number=1,
    )
    monkeypatch.setattr(check_inputs, "datasets", lambda api: [item])
    monkeypatch.setattr(check_inputs, "status", lambda *a, **kw: "complete")
    actions = []

    def download(ref, name, path, unzip):
        (Path(path) / name).write_text(
            json.dumps(
                {
                    "run": identity,
                    "stage": "stage_image",
                    "inputs": [],
                    "diagnostic": flag,
                }
            )
        )

    api = SimpleNamespace(
        dataset_list_files=lambda _: SimpleNamespace(
            files=[SimpleNamespace(name="job.json")]
        ),
        dataset_download_file=download,
        dataset_delete=lambda *a, **kw: actions.append(a),
    )
    check_inputs.check_inputs(api, A, {"20"})
    assert bool(actions) == removed


def test_public_failure_summary(capsys):
    api = SimpleNamespace(
        kernels_logs=lambda slug: (
            '[{"data":"StudioFrame motion.py 17 run\\nStudioFailure RuntimeError\\nCUDA out of memory for private text"}]'
        )
    )
    runner.report_failure(api, "sample")
    text = capsys.readouterr().out
    assert "motion.py 17 run" in text and "CUDA out of memory" in text
    assert "RuntimeError" in text and "private text" not in text


def test_bundle_registration_delay_and_inventory(monkeypatch):
    from requests import HTTPError, Response

    from scripts.bundle import verify
    from studio import kaggle_io

    response = Response()
    response.status_code = 403
    answers = iter([False] * 13 + [True, True])

    def state(_):
        if not next(answers):
            raise HTTPError(response=response)
        return "ready"

    monkeypatch.setattr(kaggle_io.time, "sleep", lambda _: None)

    def download(ref, name, path, unzip):
        (Path(path) / name).write_text(
            json.dumps({"weights": {"stages": ["stage_video"]}})
        )

    files = [
        SimpleNamespace(name="assets.json", total_bytes=20),
        SimpleNamespace(name="weights", total_bytes=40),
    ]
    api = SimpleNamespace(
        dataset_status=state,
        dataset_list_files=lambda *a, **kw: SimpleNamespace(files=files),
        dataset_download_file=download,
    )
    verify(api, B)
    files.pop()
    with pytest.raises(ValueError, match="Incomplete"):
        verify(api, B)


def test_progress_does_not_print_content(capsys):
    from scripts.session_status import summary

    summary(["StudioPhase encode", "StudioWindow 3", "example text 8/25 [0:20]"])
    log = capsys.readouterr().out
    assert "encode" in log and "'8', '25'" in log and "example text" not in log


def test_media_runtime(monkeypatch):
    from studio import worker

    monkeypatch.setattr(worker, "install", lambda *_: pytest.fail("Unexpected install"))
    worker.media_runtime()


def test_motion_residual_range():
    from studio.motion import checked, project

    layer = torch.nn.Linear(2, 1, dtype=torch.float16)
    with torch.inference_mode():
        layer.weight.fill_(2)
        layer.bias.fill_(1)
        data = torch.tensor([[[50000.0, 50000.0], [80000.0, 80000.0], [2.0, 1.0]]])
        out = checked(project(layer, data), "video latents")
        assert out.dtype == torch.float32
        torch.testing.assert_close(out, layer.float()(data), rtol=0.001, atol=0.0)
        with pytest.raises(ValueError, match="Invalid video latents"):
            checked(out * float("nan"), "video latents")


def test_stage_weights(tmp_path, monkeypatch):
    from studio import worker

    monkeypatch.setattr(
        worker.shutil, "disk_usage", lambda path: SimpleNamespace(free=20_000_000_000)
    )
    base = tmp_path / "data"
    base.mkdir()
    assets = tmp_path / "assets"
    (base / "weight").write_bytes(b"abc")
    meta = {
        "stages": ["stage_video"],
        "sha256": worker.checksum(base / "weight"),
        "path": "frame/layer",
    }
    worker.stage_files(base, assets, {"weight": meta}, "stage_video", False)
    assert not (assets / "frame/layer").is_symlink()
    assert (assets / "frame/layer").read_bytes() == b"abc"
    with pytest.raises(ValueError, match="checksum"):
        worker.stage_files(
            base,
            assets,
            {"weight": meta | {"path": "hunyuan/encoder", "sha256": "bad"}},
            "stage_video",
            False,
        )
