import importlib.util
from pathlib import Path
from types import SimpleNamespace

from huggingface_hub import CommitOperationDelete


def test_release_publisher_preserves_remote_only_checkpoints_and_community_files(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "publish_hf.py"
    spec = importlib.util.spec_from_file_location("publish_hf", script)
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)

    repo = Path(__file__).resolve().parents[1]
    calls = []

    class FakeApi:
        def create_repo(self, **kwargs):
            pass

        def model_info(self, **kwargs):
            return SimpleNamespace(sha="expected-parent")

        def list_repo_files(self, **kwargs):
            assert kwargs["revision"] == "expected-parent"
            return [
                "community/alice/model/hash/model.pt",
                "community/alice/model/hash/README.md",
                "checkpoints/community/bob/model.pt",
                "checkpoints/custom-model.pt",
                "checkpoints/validated/imrnns-qwen3-embedding-4b-comlq.pt",
                "checkpoints/validated/IMRNNS-LOGICAL-QUERIES-ADAPTER.md",
                "checkpoints/validated/minilm/imrnns-minilm-scifact.pt",
            ]

        def create_commit(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(publisher, "HfApi", FakeApi)
    monkeypatch.setattr(publisher, "parse_args", lambda: SimpleNamespace(
        repo_root=repo, repo_id="example/models", private=False,
    ))
    assert publisher.main() == 0
    assert calls[0]["parent_commit"] == "expected-parent"
    deleted = [op.path_in_repo for op in calls[0]["operations"] if isinstance(op, CommitOperationDelete)]
    assert deleted == []
    uploaded = [op.path_in_repo for op in calls[0]["operations"] if not isinstance(op, CommitOperationDelete)]
    assert "CONTRIBUTING.md" in uploaded
    assert "community/README.md" in uploaded
    assert "checkpoints/validated/imrnns-qwen3-embedding-4b-comlq.pt" not in uploaded
    assert not any("__pycache__" in filename or filename.endswith(".pyc") for filename in uploaded)
