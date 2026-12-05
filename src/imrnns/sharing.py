"""Submit self-contained IMRNN checkpoints through Hugging Face pull requests."""
from __future__ import annotations

import hashlib
import json
import pickle
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from huggingface_hub import CommitOperationAdd, HfApi, get_token, login
from huggingface_hub.errors import HfHubHTTPError

from .checkpoints import checkpoint_encoder_spec, load_model, save_checkpoint
from .hub import DEFAULT_REPO_ID

DEFAULT_MODEL_LICENSE = "cc-by-4.0"
_PUBLIC_METADATA = {
    "encoder", "encoder_model_name", "encoder_revision", "query_prefix", "passage_prefix",
    "dataset", "model_config", "training", "evaluation", "base_evaluation", "evaluation_delta",
    "beats_base_all_metrics", "seed", "objective", "optimizer", "learning_rate", "weight_decay",
    "batch_size", "epochs", "patience", "improvement_margin", "projector_initialization",
    "number_of_negatives", "negative_retrieval_method", "negative_pool", "candidate_k", "feedback_k",
    "ranking_k", "base_encoder", "base_encoder_revision", "dataset_manifest_sha256", "package_version",
    "git_commit", "environment",
}


def _slug(value: str) -> str:
    result = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:80].rstrip("-")
    if not result:
        raise ValueError("The model name must contain at least one letter or number.")
    return result


def _loading_example(repo_id: str, filename: str, revision: str | None = None) -> str:
    revision_line = f"    revision={revision!r},\n" if revision else ""
    return (
        "from imrnns import IMRNNAdapter\n\n"
        "adapter = IMRNNAdapter.from_pretrained(\n"
        f"    repo_id={repo_id!r},\n"
        f"    filename={filename!r},\n"
        f"{revision_line})"
    )


def _model_card(repo_id: str, filename: str, name: str, contributor: str, metadata: dict[str, Any]) -> str:
    # JSON strings are valid YAML scalars and cannot inject model-card front matter.
    return (
        "---\n"
        "library_name: imrnns\n"
        f"license: {json.dumps(metadata['license'])}\n"
        f"base_model: {json.dumps(metadata['encoder_model_name'])}\n"
        "tags:\n  - imrnns\n  - dense-retrieval\n  - community\n---\n\n"
        f"# {name}\n\n"
        f"Contributed by [{contributor}](https://huggingface.co/{contributor}).\n\n"
        "This community adapter uses IMRNNs by Yash Saxena, Ankur Padia, Kalpa Gunaratna, "
        "and Manas Gaur. Please credit the contributor and "
        "[cite IMRNNs](https://aclanthology.org/2026.findings-eacl.333/).\n\n"
        f"Base encoder: `{metadata['encoder_model_name']}`. "
        f"Dataset label: {json.dumps(metadata['dataset'])}.\n\n"
        "## Load\n\n"
        "Install with `python -m pip install 'imrnns>=0.3.0'`. After the submission is merged:\n\n"
        f"```python\n{_loading_example(repo_id, filename)}\n```\n\n"
        "While review is pending, use the revision printed by `imrnns upload`.\n\n"
        "## Training and evaluation metadata\n\n"
        "The following information comes from the checkpoint and is contributor supplied. "
        "It does not imply endorsement or an independently reproduced result. "
        "Fields absent from the checkpoint are omitted.\n\n"
        f"```json\n{json.dumps(metadata, indent=2, ensure_ascii=True, allow_nan=False)}\n```\n\n"
        "## Use and licensing\n\n"
        "Use embeddings from the recorded base encoder and revision. Performance depends on "
        "the dataset and candidate documents. The model license above applies to this "
        "contribution; base encoder and dataset terms also apply. "
        "[Contribution guide](https://github.com/YashSaxena21/IMRNNs/blob/main/CONTRIBUTING.md).\n"
    )


def _authenticated_api(token: str | None, interactive: bool) -> tuple[HfApi, str]:
    credential = token or get_token()
    if not credential and interactive:
        with redirect_stdout(sys.stderr):
            login(add_to_git_credential=False)
        credential = get_token()
    if not credential:
        raise ValueError(
            "Hugging Face login is required. Run `hf auth login` with a write token, "
            "or set HF_TOKEN. In a notebook, call huggingface_hub.login() first."
        )
    api = HfApi(token=credential)
    identity = api.whoami()
    username = identity.get("name", "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", username):
        raise ValueError("Hugging Face did not return a valid contributor username.")
    return api, username


def upload_checkpoint(
    checkpoint_path: str | Path,
    *,
    repo_id: str = DEFAULT_REPO_ID,
    name: str | None = None,
    license: str | None = None,
    token: str | None = None,
    interactive: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate and submit a checkpoint and generated model card in one atomic PR.

    Python callers never receive a login prompt unless ``interactive=True``.
    ``dry_run=True`` validates locally without authentication or network access.
    The default license is CC BY 4.0; pass the applicable Hub license identifier
    explicitly when publishing with other terms. No embedding caches are uploaded.
    """
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo_id)
    try:
        model, original_metadata, _, _ = load_model(checkpoint_path)
    except (pickle.UnpicklingError, EOFError) as exc:
        raise ValueError("Checkpoint could not be read with PyTorch's safe weights loader. Use a checkpoint saved by IMRNNs.") from exc
    license = license or original_metadata.get("license") or DEFAULT_MODEL_LICENSE
    if not isinstance(license, str) or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", license) or license == "other":
        raise ValueError("Use a Hugging Face license identifier, e.g. cc-by-4.0 or apache-2.0; custom 'other' terms need a manual submission.")
    if not all(torch.isfinite(value).all().item() for value in model.state_dict().values()):
        raise ValueError("Checkpoint contains non-finite weights; no files were uploaded.")
    spec = checkpoint_encoder_spec(original_metadata, model.config.input_dim)
    if spec is None:
        raise ValueError("Checkpoint must record its base encoder. Train with `imrnns run` or save encoder_model_name metadata.")
    dataset = original_metadata.get("dataset")
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("Checkpoint must record a non-empty dataset label. Train with `imrnns run` or add dataset metadata.")
    slug = _slug(name if name is not None else f"{original_metadata.get('encoder') or spec.key}-{dataset}")
    metadata = {key: value for key, value in original_metadata.items() if key in _PUBLIC_METADATA}
    metadata.update({
        "encoder_model_name": spec.model_name,
        "encoder_revision": spec.revision,
        "query_prefix": spec.query_prefix,
        "passage_prefix": spec.passage_prefix,
        "license": license,
    })
    # Validate serializability before authenticating, and omit load_model's local paths.
    json.dumps(metadata, allow_nan=False)
    try:
        api, contributor = (None, "CONTRIBUTOR") if dry_run else _authenticated_api(token, interactive)
        metadata["contributor"] = contributor
        with TemporaryDirectory(prefix="imrnns-upload-") as temporary:
            exported = Path(temporary) / "model.pt"
            save_checkpoint(exported, model, metadata)
            digest = hashlib.sha256(exported.read_bytes()).hexdigest()
            folder = f"community/{contributor}/{slug}/{digest[:16]}"
            filename = f"{folder}/model.pt"
            manifest = {
                "schema_version": 1,
                "checkpoint": "model.pt",
                "sha256": digest,
                "contributor": contributor,
                "metadata": metadata,
            }
            result: dict[str, Any] = {
                "repo_id": repo_id, "filename": filename, "sha256": digest,
                "license": license, "contributor": contributor,
            }
            card = _model_card(repo_id, filename, slug, contributor, metadata)
            if dry_run:
                return {
                    **result, "status": "dry_run", "metadata": metadata,
                    "files": [filename, f"{folder}/README.md", f"{folder}/submission.json"],
                    "load_example": _loading_example(repo_id, filename),
                }
            assert api is not None
            title = f"Add community model {contributor}/{slug} ({digest[:16]})"
            if api.file_exists(repo_id=repo_id, filename=filename, repo_type="model"):
                revision = api.model_info(repo_id=repo_id).sha
                return {
                    **result, "status": "already_available", "revision": revision, "pr_url": None,
                    "load_example": _loading_example(repo_id, filename, revision),
                }
            for discussion in api.get_repo_discussions(repo_id=repo_id, repo_type="model", author=contributor):
                if (discussion.is_pull_request and discussion.author == contributor
                        and discussion.title == title and discussion.status in {"open", "draft"}):
                    revision = api.model_info(repo_id=repo_id, revision=discussion.git_reference).sha
                    return {
                        **result, "status": "pending_review", "revision": revision,
                        "pr_url": discussion.url, "pr_revision": discussion.git_reference,
                        "load_example": _loading_example(repo_id, filename, revision),
                    }
            commit = api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                create_pr=True,
                commit_message=title,
                commit_description=(
                    f"Community adapter submitted by {contributor} with imrnns upload. "
                    f"License: {license}. SHA-256: {digest}. "
                    "Includes a loadable checkpoint, model card, and submission metadata."
                ),
                operations=[
                    CommitOperationAdd(path_in_repo=filename, path_or_fileobj=exported),
                    CommitOperationAdd(path_in_repo=f"{folder}/README.md", path_or_fileobj=card.encode()),
                    CommitOperationAdd(
                        path_in_repo=f"{folder}/submission.json",
                        path_or_fileobj=json.dumps(manifest, indent=2, allow_nan=False).encode(),
                    ),
                ],
            )
            return {
                **result, "status": "pending_review", "revision": commit.oid,
                "pr_url": commit.pr_url, "pr_revision": commit.pr_revision,
                "load_example": _loading_example(repo_id, filename, commit.oid),
            }
    except Exception as exc:
        if not isinstance(exc, HfHubHTTPError):
            # Hub releases use requests, httpx, or httpx2. Handle transport errors
            # without requiring a second HTTP client or exposing request headers.
            if isinstance(exc, OSError) or type(exc).__module__.split(".")[0] in {
                "requests", "httpx", "httpx2", "httpcore", "httpcore2",
            }:
                raise RuntimeError(
                    "Upload could not complete. Check connectivity and retry the same upload command; "
                    "completed training remains saved and existing open submissions are reused."
                ) from None
            raise
        code = exc.response.status_code if exc.response is not None else None
        if code == 401:
            detail = "Authentication failed; run `hf auth login` with a write token or check HF_TOKEN."
        elif code in {403, 404}:
            detail = "Check the repository ID, token permissions, and whether Community pull requests are enabled."
        else:
            detail = "Retry the same upload command; existing open submissions are reused."
        # Avoid including the upstream response, credentials, or request headers in CLI errors.
        raise RuntimeError(f"Hugging Face upload failed (HTTP {code or 'unknown'}). {detail}") from None
