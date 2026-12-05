from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from imrnns.checkpoints import load_model, save_checkpoint
from imrnns.sharing import upload_checkpoint


@pytest.fixture
def checkpoint(tmp_path):
    from imrnns.model import IMRNN, ModelConfig

    path = tmp_path / "trained.pt"
    save_checkpoint(path, IMRNN(ModelConfig(input_dim=8)), {
        "encoder_model_name": "example/retriever",
        "encoder_revision": "base-commit",
        "query_prefix": "query: ",
        "dataset": "my-dataset",
        "evaluation": {"NDCG@10": 0.7},
        "cache_dir": "/private/person/cache",
        "dataset_manifest": {"cache_dir": "/private/person/cache"},
        "private_notes": "do not publish",
    })
    return path


class FakeApi:
    def __init__(self):
        self.commits = []
        self.discussions = []
        self.available = False
        self.files = {}

    def whoami(self):
        return {"name": "alice"}

    def file_exists(self, **kwargs):
        return self.available

    def model_info(self, **kwargs):
        return SimpleNamespace(sha="immutable-commit")

    def get_repo_discussions(self, **kwargs):
        return iter(self.discussions)

    def create_commit(self, **kwargs):
        self.commits.append(kwargs)
        for operation in kwargs["operations"]:
            value = operation.path_or_fileobj
            self.files[operation.path_in_repo] = value if isinstance(value, bytes) else Path(value).read_bytes()
        self.discussions.append(SimpleNamespace(
            is_pull_request=True, author="alice", title=kwargs["commit_message"], status="open",
            git_reference="refs/pr/12", url="https://huggingface.co/example/models/discussions/12",
        ))
        return SimpleNamespace(
            oid="immutable-commit", pr_revision="refs/pr/12",
            pr_url="https://huggingface.co/example/models/discussions/12",
        )


@pytest.fixture
def api(monkeypatch):
    api = FakeApi()
    monkeypatch.setattr("imrnns.sharing.get_token", lambda: "test-token")
    monkeypatch.setattr("imrnns.sharing.HfApi", lambda **kwargs: api)
    return api


def test_upload_is_one_atomic_pr_with_safe_self_contained_checkpoint(checkpoint, api, tmp_path):
    before = checkpoint.read_bytes()
    result = upload_checkpoint(checkpoint)
    assert len(api.commits) == 1
    assert api.commits[0]["create_pr"] is True
    assert len(api.commits[0]["operations"]) == 3
    assert result["filename"].startswith("community/alice/example-retriever-my-dataset/")
    assert result["revision"] == "immutable-commit"
    assert "revision='immutable-commit'" in result["load_example"]
    exported = tmp_path / "downloaded.pt"
    exported.write_bytes(api.files[result["filename"]])
    assert hashlib.sha256(exported.read_bytes()).hexdigest() == result["sha256"]
    original, _, _, _ = load_model(checkpoint)
    shared, metadata, _, _ = load_model(exported)
    assert metadata["encoder_revision"] == "base-commit"
    assert metadata["query_prefix"] == "query: "
    assert metadata["contributor"] == "alice"
    assert metadata["license"] == "cc-by-4.0"
    assert "cache_dir" not in metadata
    assert "dataset_manifest" not in metadata
    assert "private_notes" not in metadata
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, shared.state_dict()[key])
    card = next(value.decode() for path, value in api.files.items() if path.endswith("README.md"))
    assert "alice" in card and "Yash Saxena" in card
    assert "contributor supplied" in card
    assert "/private/person" not in card
    manifest = json.loads(next(value for path, value in api.files.items() if path.endswith("submission.json")))
    assert manifest["sha256"] == result["sha256"]
    assert checkpoint.read_bytes() == before


def test_repeated_upload_reuses_the_open_submission(checkpoint, api):
    first = upload_checkpoint(checkpoint)
    second = upload_checkpoint(checkpoint)
    assert first["sha256"] == second["sha256"]
    assert first["pr_url"] == second["pr_url"]
    assert len(api.commits) == 1


def test_merged_submission_does_not_create_another_pr(checkpoint, api):
    api.available = True
    result = upload_checkpoint(checkpoint)
    assert result["status"] == "already_available"
    assert result["pr_url"] is None
    assert api.commits == []


def test_dry_run_requires_neither_authentication_nor_network(checkpoint, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run touched authentication or the network")

    monkeypatch.setattr("imrnns.sharing.get_token", forbidden)
    monkeypatch.setattr("imrnns.sharing.HfApi", forbidden)
    result = upload_checkpoint(checkpoint, dry_run=True)
    assert result["status"] == "dry_run"
    assert len(result["files"]) == 3


def test_missing_auth_has_actionable_error_and_never_prompts(checkpoint, monkeypatch):
    monkeypatch.setattr("imrnns.sharing.get_token", lambda: None)
    monkeypatch.setattr("imrnns.sharing.login", lambda **kwargs: pytest.fail("unexpected login"))
    with pytest.raises(ValueError, match="hf auth login"):
        upload_checkpoint(checkpoint)


def test_interactive_first_upload_can_log_in(checkpoint, api, monkeypatch):
    tokens = iter([None, "new-token"])
    monkeypatch.setattr("imrnns.sharing.get_token", lambda: next(tokens))
    calls = []
    monkeypatch.setattr("imrnns.sharing.login", lambda **kwargs: calls.append(kwargs))
    assert upload_checkpoint(checkpoint, interactive=True)["pr_url"]
    assert calls == [{"add_to_git_credential": False}]


@pytest.mark.parametrize("field,value,error", [
    ("dataset", "", "dataset label"),
    ("encoder_model_name", None, "base encoder"),
    ("evaluation", {"NDCG@10": float("nan")}, "Out of range float"),
])
def test_invalid_metadata_fails_before_authentication(checkpoint, monkeypatch, field, value, error):
    model, metadata, _, _ = load_model(checkpoint)
    metadata[field] = value
    save_checkpoint(checkpoint, model, metadata)
    monkeypatch.setattr("imrnns.sharing.get_token", lambda: pytest.fail("unexpected authentication"))
    with pytest.raises(ValueError, match=error):
        upload_checkpoint(checkpoint)


def test_nonfinite_weights_are_rejected(checkpoint):
    model, metadata, _, _ = load_model(checkpoint)
    with torch.no_grad():
        model.projector.weight.fill_(float("inf"))
    save_checkpoint(checkpoint, model, metadata)
    with pytest.raises(ValueError, match="non-finite"):
        upload_checkpoint(checkpoint, dry_run=True)


def test_saved_license_is_preserved_unless_explicitly_overridden(checkpoint):
    model, metadata, _, _ = load_model(checkpoint)
    metadata["license"] = "apache-2.0"
    save_checkpoint(checkpoint, model, metadata)
    assert upload_checkpoint(checkpoint, dry_run=True)["license"] == "apache-2.0"
    assert upload_checkpoint(checkpoint, dry_run=True, license="cc-by-4.0")["license"] == "cc-by-4.0"


def test_upload_error_does_not_print_upstream_secrets(checkpoint, api):
    from huggingface_hub.errors import HfHubHTTPError

    def fail(**kwargs):
        raise HfHubHTTPError(
            "secret-token-should-not-be-shown",
            response=SimpleNamespace(status_code=503, headers={}, request=None),
        )

    api.create_commit = fail
    with pytest.raises(RuntimeError, match="Retry the same upload") as error:
        upload_checkpoint(checkpoint)
    assert "secret-token" not in str(error.value)


def test_interrupted_upload_is_recoverable(checkpoint, api):
    def fail(**kwargs):
        raise ConnectionError("network unavailable")

    api.create_commit = fail
    with pytest.raises(RuntimeError, match="retry the same upload"):
        upload_checkpoint(checkpoint)


def test_corrupt_checkpoint_is_rejected_without_authentication(tmp_path, monkeypatch):
    checkpoint = tmp_path / "corrupt.pt"
    checkpoint.write_bytes(b"not a checkpoint")
    monkeypatch.setattr("imrnns.sharing.get_token", lambda: pytest.fail("unexpected authentication"))
    with pytest.raises(ValueError, match="safe weights loader"):
        upload_checkpoint(checkpoint)
