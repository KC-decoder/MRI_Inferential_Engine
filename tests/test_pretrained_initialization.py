from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from federated.training import pretrained
from federated.training import train_centralized as training
from federated.training.pipeline_contract import load_contract
from federated.training.prediction import predict_full_volume
from scripts.verify_pretrained_initialization import atomic_json, compare_predictions
from scripts import verify_pretrained_initialization as verification

ROOT = Path(__file__).parents[1]


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(321)
    source = torch.nn.Linear(3, 2)
    path = tmp_path / "synthetic.pt"
    torch.save(source.state_dict(), path)
    spec = json.loads((ROOT / "configs/pretrained-monai-brats-0.5.4.json").read_text())
    spec["sha256"] = pretrained.sha256_file(path)
    return source, path, spec


def test_strict_initialization_checks_every_tensor(checkpoint, monkeypatch):
    source, path, spec = checkpoint
    model = torch.nn.Linear(3, 2)
    original = model.load_state_dict
    observed = []

    def load(state, strict):
        observed.append(strict)
        return original(state, strict=strict)

    monkeypatch.setattr(model, "load_state_dict", load)
    receipt = pretrained.initialize_pretrained(model, path, spec)
    assert observed == [True]
    assert receipt["all_state_tensors_equal"]
    assert receipt["optimizer_state_loaded"] is False
    assert receipt["state_tensor_count"] == 2
    assert pretrained.state_dict_digest(model) == pretrained.state_dict_digest(source)
    assert all(p.grad is None for p in model.parameters())


def test_bad_digest_is_rejected_before_deserialization(checkpoint, monkeypatch):
    _, path, spec = checkpoint
    spec["sha256"] = "0" * 64

    def forbidden(*args, **kwargs):
        raise AssertionError("deserialization must not happen before checksum verification")

    monkeypatch.setattr(torch, "load", forbidden)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pretrained.initialize_pretrained(torch.nn.Linear(3, 2), path, spec)


@pytest.mark.parametrize("problem", ["missing", "extra", "shape", "dtype", "nonfinite", "wrapped"])
def test_incompatible_checkpoint_fails_without_mutating_model(checkpoint, problem):
    source, path, spec = checkpoint
    state = deepcopy(source.state_dict())
    if problem == "missing":
        del state["bias"]
    elif problem == "extra":
        state["extra"] = torch.zeros(1)
    elif problem == "shape":
        state["weight"] = torch.zeros(2, 4)
    elif problem == "dtype":
        state["weight"] = state["weight"].double()
    elif problem == "nonfinite":
        state["weight"][0, 0] = float("nan")
    else:
        state = {"model": state, "optimizer": {}}
    torch.save(state, path)
    spec["sha256"] = pretrained.sha256_file(path)
    model = torch.nn.Linear(3, 2)
    before = pretrained.state_dict_digest(model)
    with pytest.raises(ValueError):
        pretrained.initialize_pretrained(model, path, spec)
    assert pretrained.state_dict_digest(model) == before


def test_silent_or_incomplete_loading_is_detected(checkpoint, monkeypatch):
    _, path, spec = checkpoint
    model = torch.nn.Linear(3, 2)
    monkeypatch.setattr(model, "load_state_dict", lambda state, strict: None)
    with pytest.raises(RuntimeError, match="does not exactly match"):
        pretrained.initialize_pretrained(model, path, spec)


def test_no_random_fallback_when_checkpoint_is_unspecified(monkeypatch):
    config = json.loads((ROOT / "configs/train-centralized-brats2023.json").read_text())
    monkeypatch.delenv("BRATS_PRETRAINED_CHECKPOINT", raising=False)
    with pytest.raises(ValueError, match="random fallback is disabled"):
        pretrained.initialize_from_config(torch.nn.Linear(3, 2), config, load_contract())


@pytest.mark.parametrize("field,value", [("revision", "wrong"), ("bundle_version", "0.0"), ("sha256", "short"), ("format", "wrapped")])
def test_wrong_specification_is_rejected(checkpoint, tmp_path, field, value):
    _, _, spec = checkpoint
    spec[field] = value
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        pretrained.load_checkpoint_spec(path, load_contract())


def test_explicit_checkpoint_overrides_environment(checkpoint, tmp_path, monkeypatch):
    source, path, spec = checkpoint
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    config = {"initialization": {"kind": "verified_pretrained", "checkpoint_spec": str(spec_path)}}
    monkeypatch.setenv("BRATS_PRETRAINED_CHECKPOINT", "/does/not/exist")
    model = torch.nn.Linear(3, 2)
    receipt = pretrained.initialize_from_config(model, config, load_contract(), path)
    assert receipt["spec_sha256"] == pretrained.sha256_file(spec_path)
    assert pretrained.state_dict_digest(model) == pretrained.state_dict_digest(source)


def test_trainer_rejects_bad_checkpoint_before_creating_optimizer(checkpoint, tmp_path, monkeypatch):
    _, path, _ = checkpoint
    config = json.loads((ROOT / "configs/train-centralized-brats2023.json").read_text())
    config["pipeline_contract"] = str(ROOT / config["pipeline_contract"])
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"subjects": {"train": ["case"], "validation": ["case2"]}}))
    monkeypatch.setattr(training, "load_subjects", lambda path: {})
    monkeypatch.setattr(training, "repository_commit", lambda: "0" * 40)
    monkeypatch.setattr(training, "build_model", lambda config: torch.nn.Linear(3, 2))

    def forbidden(*args, **kwargs):
        raise AssertionError("optimizer must not be created when initialization fails")

    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    monkeypatch.setattr("sys.argv", ["trainer", "--config", str(config_path), "--manifest", "unused", "--splits", str(splits), "--output-dir", str(tmp_path / "output"), "--device", "cpu", "--pretrained-checkpoint", str(path)])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        training.main()
    assert not (tmp_path / "output").exists()


def test_prediction_comparison_rejects_mask_difference_even_with_close_logits():
    contract = load_contract()
    logits = torch.zeros(1, 3, 2, 2, 2)
    expected = logits.clone()
    mask = torch.ones(3, 2, 2, 2, dtype=torch.bool).numpy()
    result = compare_predictions(logits, expected, mask, contract, "fp32")
    assert result["logits_equal"]
    mask[0, 0, 0, 0] = False
    with pytest.raises(ValueError, match="prediction mismatch"):
        compare_predictions(logits, expected, mask, contract, "fp32")


def test_failure_receipt_replaces_stale_success_atomically(tmp_path):
    path = tmp_path / "receipt.json"
    atomic_json(path, {"status": "passed"})
    atomic_json(path, {"status": "failed"})
    assert json.loads(path.read_text())["status"] == "failed"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["receipt.json"]


def test_host_identity_preserves_uncommitted_source_state(monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("Git is not installed in this container")

    monkeypatch.setattr(verification.subprocess, "check_output", unavailable)
    monkeypatch.setenv("VERIFICATION_SOURCE_IDENTITY", json.dumps({
        "federated": {"head": "a" * 40, "dirty": True, "status": [" M trainer.py"]},
    }))
    result = verification.source_identity(Path("/review"), "federated")
    assert result["head"] == "a" * 40
    assert result["dirty"] is True
    assert result["status"] == [" M trainer.py"]


def test_missing_git_identity_is_explicit_not_a_clean_tree(monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(verification.subprocess, "check_output", unavailable)
    monkeypatch.delenv("VERIFICATION_SOURCE_IDENTITY", raising=False)
    result = verification.source_identity(Path("/review"), "federated")
    assert result["dirty"] is None
    assert result["head"] is None


@pytest.mark.parametrize("enabled", [True, False])
def test_prediction_does_not_silently_disable_cudnn(enabled):
    contract = deepcopy(load_contract())
    contract["evaluation"]["roi_size"] = [8, 8, 8]

    class Probe(torch.nn.Module):
        def forward(self, x):
            assert torch.backends.cudnn.enabled is enabled
            assert torch.backends.cudnn.allow_tf32 is False
            assert torch.backends.cudnn.deterministic is True
            assert torch.backends.cudnn.benchmark is False
            return x[:, :3]

    with torch.backends.cudnn.flags(enabled=enabled, allow_tf32=False, deterministic=False):
        model = Probe().train()
        result = predict_full_volume(model, torch.zeros(1, 4, 8, 8, 8), contract, torch.device("cpu"), False)
        assert result.shape == (1, 3, 8, 8, 8)
        assert model.training
        assert torch.backends.cudnn.enabled is enabled
        assert torch.backends.cudnn.deterministic is False
