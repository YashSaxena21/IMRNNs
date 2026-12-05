import pytest

from imrnns import IMRNNAdapter
from imrnns.checkpoints import save_checkpoint
from imrnns.hub import download_checkpoint
from imrnns.model import IMRNN, ModelConfig


def test_community_checkpoint_loads_from_its_metadata_without_root_config(tmp_path, monkeypatch):
    checkpoint = tmp_path / "community.pt"
    save_checkpoint(checkpoint, IMRNN(ModelConfig(input_dim=8)), {
        "encoder_model_name": "example/encoder", "encoder_revision": "pinned-base",
        "query_prefix": "query: ", "passage_prefix": "passage: ", "dataset": "custom",
    })
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(checkpoint)

    monkeypatch.setattr("imrnns.hub.hf_hub_download", download)
    adapter = IMRNNAdapter.from_pretrained(
        repo_id="alice/models", filename="community/alice/custom/hash/model.pt",
        revision="refs/pr/12", load_encoder=False, local_files_only=True, token="private-test-token",
    )
    assert len(calls) == 1
    assert calls[0]["filename"].endswith("model.pt")
    assert calls[0]["revision"] == "refs/pr/12"
    assert calls[0]["local_files_only"] is True
    assert calls[0]["token"] == "private-test-token"
    assert adapter.encoder_spec.model_name == "example/encoder"
    assert adapter.encoder_spec.revision == "pinned-base"
    assert adapter.encoder_spec.query_prefix == "query: "
    assert adapter.metadata["repo_id"] == "alice/models"


@pytest.mark.parametrize("filename", ["", "/model.pt", "../model.pt", "folder/../model.pt", "folder\\model.pt", "./model.pt"])
def test_invalid_community_paths_are_rejected_without_network(filename, monkeypatch):
    monkeypatch.setattr("imrnns.hub.hf_hub_download", lambda **kwargs: pytest.fail("unexpected download"))
    with pytest.raises(ValueError, match="relative Hugging Face"):
        download_checkpoint(filename=filename)


def test_download_requires_a_filename_or_release_coordinates():
    with pytest.raises(ValueError, match="both encoder and dataset"):
        download_checkpoint()


def test_loading_the_wrong_encoder_rejects_dimension_mismatch(tmp_path, monkeypatch):
    checkpoint = tmp_path / "custom.pt"
    save_checkpoint(checkpoint, IMRNN(ModelConfig(input_dim=8)), {"encoder_model_name": "example/encoder"})
    monkeypatch.setattr("imrnns.hub.hf_hub_download", lambda **kwargs: str(checkpoint))
    with pytest.raises(ValueError, match="expects 8"):
        IMRNNAdapter.from_pretrained(filename="model.pt", encoder="minilm", load_encoder=False)


def test_private_base_encoder_receives_explicit_token(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    checkpoint = tmp_path / "private.pt"
    save_checkpoint(checkpoint, IMRNN(ModelConfig(input_dim=8)), {
        "encoder_model_name": "example/private-encoder", "encoder_revision": "pinned-base",
    })
    calls = []

    def encoder(name, **kwargs):
        calls.append((name, kwargs))
        return object()

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=encoder))
    monkeypatch.setattr("imrnns.hub.hf_hub_download", lambda **kwargs: str(checkpoint))
    IMRNNAdapter.from_pretrained(filename="model.pt", token="private-test-token")
    assert calls[0] == ("example/private-encoder", {
        "device": "cpu", "revision": "pinned-base", "token": "private-test-token",
    })
