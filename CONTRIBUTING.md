# Contributing to IMRNNs

You can contribute a trained model with one command. You do not need to clone
the GitHub repository or create your own Hugging Face repository.

## Share a trained model

Use Python 3.10–3.12 and install the current package:

```bash
python -m pip install --upgrade imrnns
imrnns upload ./checkpoints/imrnns-minilm-scifact.pt
```

The command checks the checkpoint, reads its base encoder and training metadata,
creates a model card with your attribution, and submits all three files in a
single pull request to the
[official Hugging Face repository](https://huggingface.co/yashsaxena21/IMRNNs).
It prints the submission URL and a Python loading example pinned to the uploaded
revision. Your model is available at that revision while maintainers review it;
it appears on the repository's main branch after acceptance.

### First-time authentication

Create a [Hugging Face account](https://huggingface.co/join) and a personal
[write token](https://huggingface.co/settings/tokens). In an interactive terminal,
the upload command prompts for login if no saved token is available. Paste your
token at the hidden prompt. Subsequent uploads reuse the saved login.

You can also sign in beforehand with `hf auth login`. In a notebook, run:

```python
from huggingface_hub import login
login()
```

For automated jobs, provide `HF_TOKEN` through your secret manager and use
`--no-input`. Do not put credentials in checkpoints, scripts, or model cards.

### Train and submit in one workflow

```bash
python -m pip install --upgrade "imrnns[train,eval]"
imrnns run --encoder minilm --dataset scifact --output-dir ./checkpoints --upload
```

Use `--dataset-path ./my_dataset` for your own BEIR-format data. The
[training guide](https://github.com/YashSaxena21/IMRNNs#training-and-evaluation)
documents dataset layout, caching, encoders, and configurable training settings.
`imrnns train --upload` also works with an existing compatible cache.

If an upload fails after training, the checkpoint and training report remain
available. Retry `imrnns upload <checkpoint>`; no retraining is necessary.
Repeating an upload reuses its existing open submission, or reports that the
same contribution is already on the main branch.

### Preview and optional settings

```bash
imrnns upload ./checkpoints/imrnns-minilm-scifact.pt --dry-run
imrnns upload ./checkpoints/imrnns-minilm-scifact.pt --name my-domain-adapter
```

`--dry-run` checks the checkpoint and prints the planned files and metadata
without authentication or network access. Its contributor placeholder and hash
are replaced when the authenticated submission is prepared.
Use `--json` for machine-readable output; the default displays a readable
submission link and a Python example you can copy directly.

The saved model license is preserved; when none is recorded, the default is
**CC BY 4.0**, matching this project. Uploading publishes your contribution under
that license. Use `--license <hub-license-id>` for another applicable standard
license, or `--upload-license <hub-license-id>` when training. Custom license
text requires a manual submission. Only submit weights and information you are
entitled to share, and document any base-model or dataset restrictions in the PR.

`--repo-id <owner/existing-model-repo>` selects another existing repository and
still creates a reviewable PR. The training equivalent is `--upload-repo-id`.

The shared copy includes model weights and selected reproducibility metadata.
Known local cache paths, dataset manifests, and unrelated checkpoint metadata
are omitted; the original file is unchanged. Caches, training corpora, and
credentials are not bundled. Check dataset labels and training metadata before
publishing; use the preview to inspect what will be shared.

### Python API

```python
from imrnns import upload_checkpoint

submission = upload_checkpoint("./checkpoints/imrnns-minilm-scifact.pt")
print(submission["pr_url"])
print(submission["load_example"])
```

The Python API uses a saved login, `HF_TOKEN`, or an explicit `token=` argument.
It does not prompt unless `interactive=True` is supplied. `dry_run=True` previews
locally. Do not log explicit tokens.

## Load a contributed model

Copy the complete loading example printed by the upload command. It uses:

```python
from imrnns import IMRNNAdapter

adapter = IMRNNAdapter.from_pretrained(
    repo_id="yashsaxena21/IMRNNs",
    filename="community/CONTRIBUTOR/MODEL/HASH/model.pt",
    revision="COMMIT_FROM_UPLOAD_OUTPUT",
)
```

Replace the placeholders with the printed values. The checkpoint identifies its
base encoder, revision, dimension, and prefixes automatically. Pass
`load_encoder=False` to use existing embeddings. `token=` supports private
repositories. `local_files_only=True` uses an already populated local cache.

You can also download with `imrnns download --filename <path> --revision <commit>`.

## Review and storage

Each contribution lives under `community/<hf-username>/<model-name>/<hash>/` and
contains `model.pt`, `README.md`, and `submission.json`. The hash identifies the
published checkpoint; a different model or license produces a separate version.
The publisher only prunes files in its managed `checkpoints/validated/` directory
and preserves community contributions.

Maintainers review checkpoint compatibility, attribution, licensing, base encoder
and dataset details, and reproducibility information. They can request further
details through the Hugging Face PR. Reported metrics are contributor supplied;
accepting a community model does not make it the default released checkpoint.
Use held-out data for evaluation and describe the splits and any restrictions.

For a model already hosted elsewhere, use the
[GitHub model submission form](https://github.com/YashSaxena21/IMRNNs/issues/new?template=model_submission.yml).
You do not need that form when using `imrnns upload`.

## Code and documentation

Open a focused GitHub pull request with the change and relevant checks:

```bash
python -m pip install -e ".[dev]"
ruff check src tests scripts examples
pytest
python -m build
twine check dist/*
```

PyPI distributes the maintained Python library. Contributors submit package
changes through GitHub; maintainers publish releases. Trained weights are shared
through Hugging Face. Preserve the project authors' attribution and credit
community contributors when redistributing their work.
