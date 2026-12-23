import json

import pytest
import torch
from safetensors.torch import save_file

from scripts.session_status import summary
from studio.motion import FrameWeights, cache_limits, layer_loader, load_tensor


def fixture_weights(folder):
    # Exercise every finite E4M3 byte, including signed zeros and subnormals.
    values = torch.arange(256, dtype=torch.uint8)
    matrix = values[(values & 127) != 127].view(torch.float8_e4m3fn).reshape(2, 127)
    matrices = {"weight": matrix, "weight.scale": torch.tensor([0.0023])}
    biases = {"bias": torch.tensor([1.25, -0.75], dtype=torch.float16)}
    index = {}
    for filename, tensors in (("a", matrices), ("b", biases)):
        save_file(tensors, str(folder / filename))
        index.update({name: filename for name in tensors})
    (folder / "index").write_text(json.dumps({"weight_map": index}))
    return index


@pytest.mark.parametrize("gpu,host", [(2**30, 0), (0, 1024), (8, 254)])
def test_cached_layers_are_exact_without_reopening_files(tmp_path, gpu, host):
    index = fixture_weights(tmp_path)
    reference = load_tensor(tmp_path, index, "weight", "cpu")
    bias = load_tensor(tmp_path, index, "bias", "cpu")
    cache = FrameWeights(gpu, host, "cpu")
    layer = torch.nn.Linear(127, 2, device="meta")
    x = torch.linspace(-1, 1, 127, dtype=torch.float16)
    with torch.inference_mode():
        layer_loader(layer, tmp_path, "index", cache)
        for shard in ("a", "b"):
            (tmp_path / shard).unlink()
        for _ in range(3):
            torch.testing.assert_close(
                cache.get(tmp_path, index, "weight"), reference, rtol=0, atol=0
            )
            torch.testing.assert_close(
                layer(x), torch.nn.functional.linear(x, reference, bias), rtol=0, atol=0
            )
            assert all(p.is_meta for p in layer.parameters())
        with pytest.raises(RuntimeError):
            layer(x[:2])
        assert all(p.is_meta for p in layer.parameters())
    assert cache.gpu_bytes <= gpu and cache.host_bytes <= host
    assert cache.hits == 11 and cache.misses == 0


def test_insufficient_cache_falls_back_to_shard(tmp_path):
    index = fixture_weights(tmp_path)
    cache = FrameWeights(0, 4, "cpu")
    cache.preload(tmp_path, index)
    torch.testing.assert_close(
        cache.get(tmp_path, index, "weight"),
        load_tensor(tmp_path, index, "weight", "cpu"),
    )
    assert cache.misses == 1 and cache.host_bytes == 4
    assert cache_limits(2**30, 15_000_000_000) == (0, 0)
    assert cache_limits(16 * 2**30, 0) == (5632 * 2**20, 9 * 2**30)
    assert cache_limits(9 * 2**30, 13_000_000_000) == (2**30, 1_000_000_000)


@pytest.mark.parametrize("can_pin", [True, False])
def test_host_slabs_and_unpinned_fallback(tmp_path, monkeypatch, can_pin):
    index = fixture_weights(tmp_path)
    original = torch.empty

    def allocate(size, **kw):
        if kw.pop("pin_memory", False):
            if not can_pin:
                raise RuntimeError("Host pinning unavailable")
            size = 1024
        return original(size, **kw)

    monkeypatch.setattr(torch, "empty", allocate)
    cache = FrameWeights(0, 2**30)
    cache.preload(tmp_path, index)
    assert cache.pinned_bytes == (254 if can_pin else 0)
    assert cache.host_bytes == 262
    assert cache.tensors["weight"].dtype == torch.float8_e4m3fn
    assert cache.tensors["weight"].shape == (2, 127)


def test_show_only_current_window_progress(capsys):
    events = ["StudioWindow 1", "StudioStep 5 25 52.1 private data"]
    summary(events)
    log = capsys.readouterr().out
    assert "5/25 after 52.1s" in log and "private" not in log
    summary(events + ["StudioWindow 2", "StudioPhase generate"])
    assert "5/25" not in capsys.readouterr().out
