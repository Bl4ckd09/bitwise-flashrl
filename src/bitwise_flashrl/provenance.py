"""Evidence for one experiment. Hashes detect mismatches, not forged reports."""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import subprocess
import uuid


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(value) -> str:
    return sha(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def _files(root: Path, script: str) -> dict[str, str]:
    paths = [root / "scripts" / script, *(root / "src/bitwise_flashrl").rglob("*.py")]
    if script in ("train_grpo_lora.py", "verify_bitwise_kl0.py"):
        paths.append(root / "prompts_math.json")
    return {str(p.relative_to(root)): sha(p.read_bytes()) for p in sorted(paths)}


def launch(root: Path, script: str, launcher: str | None = None) -> dict:
    """Capture the checkout before dispatch. Workers need no .git directory."""
    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=root)

    commit = git("rev-parse", "HEAD").decode().strip()
    files = _files(root, script)
    paths = ["src/bitwise_flashrl", *files]
    if launcher:
        paths.append(launcher)
    if git("status", "--porcelain", "--untracked-files=all", "--", *paths):
        raise ValueError("Commit changes to experiment sources before running")
    for name, checksum in files.items():
        if sha(git("show", f"{commit}:{name}")) != checksum:
            raise ValueError(f"Source differs from commit: {name}")
    return {"run_id": uuid.uuid4().hex, "commit": commit, "files": files, "launcher": launcher}


def verify_source(root: Path, script: str, source: dict) -> None:
    if not re.fullmatch("[0-9a-f]{40}", source["commit"]) or _files(root, script) != source["files"]:
        raise ValueError("Experiment sources differ from launch manifest")
    if not re.fullmatch("[0-9a-f]{32}", source["run_id"]):
        raise ValueError("Invalid run ID")


def begin(script_path: str, args) -> dict:
    script = Path(script_path).resolve()
    root = script.parents[1]
    raw = os.environ.get("FLASHRL_SOURCE")
    source = json.loads(raw) if raw else launch(root, script.name)
    verify_source(root, script.name, source)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    versions = {}
    for name in ("torch", "vllm", "transformers", "peft", "datasets"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return {**source, "config": config, "config_sha256": fingerprint(config), "packages": versions}


def write_report(path: Path, report: dict) -> None:
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(data)


def save_local(root: Path, source: dict, report: dict, filename: str) -> Path:
    evidence = report["provenance"]
    if any(evidence[k] != v for k, v in source.items()):
        raise ValueError("Returned report does not match this launch")
    if fingerprint(evidence["config"]) != evidence["config_sha256"]:
        raise ValueError("Configuration mismatch")
    path = root / "results" / "runs" / source["run_id"] / filename
    write_report(path, report)
    return path


def training_summary(directory: Path, run_id: str) -> dict:
    if not re.fullmatch("[0-9a-f]{32}", run_id):
        raise ValueError("Invalid training run ID")
    root = directory.resolve() / run_id
    reports = list(root.glob("grpo_*_summary.json"))
    if len(reports) != 1:
        raise ValueError("Expected exactly one training summary")
    if reports[0].resolve() != reports[0]:
        raise ValueError("Training report outside selected run")
    report = json.loads(reports[0].read_bytes())
    if report["provenance"]["run_id"] != run_id:
        raise ValueError("Training run ID mismatch")
    return report


def training_checkpoint(directory: Path, run_id: str, model: str, alpha: float, expected: str):
    """Select only the requested run. Never substitute a legacy checkpoint."""
    report = training_summary(directory, run_id)
    if fingerprint(report) != expected:
        raise ValueError("Training summary differs from local evidence")
    root = directory.resolve() / run_id
    evidence = report["provenance"]
    config = evidence["config"]
    if (evidence["run_id"] != run_id or fingerprint(config) != evidence["config_sha256"]
            or (config.get("model_name") or config["model"]) != model
            or config["lora_alpha"] != alpha or not config["save_lora"]):
        raise ValueError("Training configuration mismatch")
    if not re.fullmatch("[a-f0-9]{64}", report.get("checkpoint_sha256") or ""):
        raise ValueError("Missing checkpoint digest")
    if not re.fullmatch("[a-f0-9]{40}", evidence["commit"]):
        raise ValueError("Missing training commit")
    path = root / "checkpoints" / Path(report["lora_checkpoint"]).name
    if path.resolve() != path.absolute() or not path.is_file():
        raise ValueError("Expected a regular checkpoint inside the selected run")
    binding = {
        "training_run_id": run_id,
        "training_commit": evidence["commit"],
        "training_seed": config["seed"],
        "training_config_sha256": evidence["config_sha256"],
        "training_summary_sha256": fingerprint(report),
        "checkpoint_sha256": report["checkpoint_sha256"],
        "model_revision": evidence["model_revision"],
    }
    if not re.fullmatch("[a-f0-9]{40}", binding["model_revision"] or ""):
        raise ValueError("Missing model revision for linked evaluation")
    return path, binding


def checkpoint_bytes(path: Path, expected: str | None) -> tuple[bytes, str]:
    data = path.read_bytes()
    checksum = sha(data)
    if expected is not None and checksum != expected:
        raise ValueError("Checkpoint digest mismatch")
    return data, checksum


def model_revision(model: str, config) -> str | None:
    """An existing HF snapshot path or the revision resolved by Transformers."""
    revision = getattr(config, "_commit_hash", None)
    if revision:
        return revision
    name = Path(model).name
    return name if re.fullmatch("[0-9a-f]{40}", name) else None
