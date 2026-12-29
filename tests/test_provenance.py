from argparse import Namespace
import json
import subprocess

import pytest

from bitwise_flashrl import provenance as p


def fixture_repo(root):
    files = ["src/bitwise_flashrl/grpo.py", "scripts/train_grpo_lora.py",
             "modal_grpo.py", "prompts_math.json"]
    for name in files:
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("[]")
    for cmd in (["init", "-q"], ["add", "."],
                ["-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "test"]):
        subprocess.run(["git", *cmd], cwd=root, check=True)
    return root / files[1]


def test_source_binding_and_run_isolation(tmp_path, monkeypatch):
    script = fixture_repo(tmp_path)
    first, second = [p.launch(tmp_path, script.name, "modal_grpo.py") for _ in range(2)]
    assert first["commit"] == second["commit"]
    assert first["run_id"] != second["run_id"]
    monkeypatch.setenv("FLASHRL_SOURCE", json.dumps(first))
    evidence = p.begin(str(script), Namespace(seed=43, out_dir=tmp_path))
    assert evidence["config"]["seed"] == 43
    report = {"provenance": evidence}
    p.save_local(tmp_path, first, report, "result.json")
    with pytest.raises(FileExistsError):
        p.save_local(tmp_path, first, report, "result.json")
    with pytest.raises(ValueError, match="launch"):
        p.save_local(tmp_path, second, report, "result.json")
    evidence["config"]["seed"] = 44
    with pytest.raises(ValueError, match="Configuration"):
        p.save_local(tmp_path, first, report, "changed.json")
    script.write_text("changed")
    with pytest.raises(ValueError, match="manifest"):
        p.begin(str(script), Namespace(seed=43))
    with pytest.raises(ValueError, match="Commit changes"):
        p.launch(tmp_path, script.name)


@pytest.fixture
def trained(tmp_path):
    run_id = "a" * 32
    run = tmp_path / run_id
    path = run / "checkpoints" / "adapter.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"training weights")
    config = dict(seed=43, model="Qwen/Qwen3-8B", lora_alpha=64, save_lora=True)
    source = dict(config=config, config_sha256=p.fingerprint(config),
                  run_id=run_id, commit="b" * 40, model_revision="c" * 40)
    report = dict(provenance=source, lora_checkpoint=str(path),
                  checkpoint_sha256=p.sha(path.read_bytes()))
    summary = run / "grpo_fixture_summary.json"
    p.write_report(summary, report)
    return (tmp_path, run_id, config["model"], 64, p.fingerprint(report)), summary, report


def test_checkpoint_substitution(trained):
    args, _, report = trained
    path, binding = p.training_checkpoint(*args)
    assert binding["training_seed"] == 43
    assert binding["training_summary_sha256"] == p.fingerprint(report)
    assert p.checkpoint_bytes(path, binding["checkpoint_sha256"])[0] == b"training weights"
    path.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="digest"):
        p.checkpoint_bytes(path, binding["checkpoint_sha256"])


@pytest.mark.parametrize("field,value", [("seed", 44), ("model", "other"),
                                        ("save_lora", False), ("lora_alpha", 32)])
def test_config_substitution(trained, field, value):
    args, file, report = trained
    report["provenance"]["config"][field] = value
    file.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="local evidence"):
        p.training_checkpoint(*args)


def test_unbound_or_ambiguous_checkpoint(trained):
    args, file, report = trained
    for override in ((1, "../other"), (1, "d"*32), (2, "other"), (3, 32)):
        changed = list(args)
        changed[override[0]] = override[1]
        with pytest.raises(ValueError):
            p.training_checkpoint(*changed)
    report["checkpoint_sha256"] = None
    file.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="digest"):
        p.training_checkpoint(*args[:-1], p.fingerprint(report))
    p.write_report(file.with_name("grpo_extra_summary.json"), report)
    with pytest.raises(ValueError, match="exactly one"):
        p.training_checkpoint(*args)
