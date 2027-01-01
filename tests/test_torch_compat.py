from types import SimpleNamespace

from utils.torch_compat import patch_torch_load, safe_torch_load


def test_patch_torch_load_defaults_weights_only_false_and_is_idempotent():
    calls = []

    def fake_load(path, map_location=None, weights_only=True):
        calls.append((path, map_location, weights_only))
        return {"ok": True}

    fake_torch = SimpleNamespace(load=fake_load)

    assert patch_torch_load(fake_torch) is True
    assert patch_torch_load(fake_torch) is False

    fake_torch.load("model.pth", map_location="cpu")
    fake_torch.load("safe.pth", weights_only=True)

    assert calls == [
        ("model.pth", "cpu", False),
        ("safe.pth", None, True),
    ]


def test_patch_torch_load_skips_legacy_signature():
    def legacy_load(path, map_location=None):
        return {"path": path, "map_location": map_location}

    fake_torch = SimpleNamespace(load=legacy_load)

    assert patch_torch_load(fake_torch) is False
    assert safe_torch_load("legacy.pth", map_location="cpu", torch_module=fake_torch) == {
        "path": "legacy.pth",
        "map_location": "cpu",
    }


def test_safe_torch_load_passes_weights_only_when_supported():
    seen = {}

    def modern_load(path, map_location=None, weights_only=True):
        seen["args"] = (path, map_location, weights_only)
        return {"loaded": True}

    fake_torch = SimpleNamespace(load=modern_load)
    res = safe_torch_load("ckpt.pth", map_location="cpu", weights_only=False, torch_module=fake_torch)

    assert res == {"loaded": True}
    assert seen["args"] == ("ckpt.pth", "cpu", False)
