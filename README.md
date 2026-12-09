<p align="center">
  <img src="https://huggingface.co/yashsaxena21/IMRNNs/resolve/0e798a9289da046533a3f666a6cdeb6e59815681/assets/brand/imrnns-icon-card.png" alt="IMRNNs project mark" width="80" height="80">
</p>

<h1 align="center">IMRNNs: Interpretable adapters for dense retrieval</h1>

<p align="center">
  <strong>Interpretable Modular Retrieval Neural Networks</strong><br>
  Improve document ranking and inspect what changed, without retraining your embedding model.
</p>

<p align="center">
  <img src="https://huggingface.co/yashsaxena21/IMRNNs/resolve/0e798a9289da046533a3f666a6cdeb6e59815681/assets/brand/eacl-2026-logo-card.png" alt="EACL 2026" height="42"><br>
  <a href="https://aclanthology.org/2026.findings-eacl.333/"><strong>Published in Findings of EACL 2026</strong></a>
</p>

<p align="center">
  <a href="https://umbc.edu/"><img src="https://huggingface.co/yashsaxena21/IMRNNs/resolve/0e798a9289da046533a3f666a6cdeb6e59815681/assets/brand/umbc-logo-card.png" alt="University of Maryland, Baltimore County" height="40"></a>
  &nbsp;&nbsp;
  <a href="https://kai2.umbc.edu/"><img src="https://huggingface.co/yashsaxena21/IMRNNs/resolve/0e798a9289da046533a3f666a6cdeb6e59815681/assets/brand/kai2-logo-card.jpg" alt="KAI² Lab" height="40"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/imrnns/"><img src="https://img.shields.io/pypi/v/imrnns" alt="PyPI release"></a>
  <a href="https://github.com/YashSaxena21/IMRNNs/actions/workflows/test.yml"><img src="https://github.com/YashSaxena21/IMRNNs/actions/workflows/test.yml/badge.svg?branch=main" alt="GitHub package tests"></a>
  <a href="https://huggingface.co/yashsaxena21/IMRNNs">Hugging Face checkpoints</a>
  · <a href="https://yashsaxena21.github.io/IMRNNs-web/">Project website</a>
</p>

**IMRNNs (Interpretable Modular Retrieval Neural Networks)** is a lightweight,
**interpretable dense retrieval adapter** for semantic search and retrieval-augmented
generation (RAG).

At inference time, IMRNNs adapts both sides of dense retrieval. The Query
Adapter conditions each candidate document embedding on the query. The
Document Adapter uses feedback from the initial candidate set to refine
the query embedding. Candidates are scored by cosine similarity in the
adapted embedding space. The base encoder stays frozen, and the adaptation
happens inside dense retrieval rather than in a separate cross-encoder
stage. You can inspect how the representations and scores change.

## Choose a checkpoint

| Task | Frozen encoder | Held-out nDCG@10, base → adapted | Get started |
| --- | --- | ---: | --- |
| Scientific claim retrieval (SciFact) | MiniLM | 0.6451 → **0.6917** | [CPU quickstart](#five-minute-quick-start) |
| Contract clause retrieval (CUAD) | Qwen3-Embedding-4B | 0.4049 → **0.5630** | [Legal adapter guide](https://huggingface.co/yashsaxena21/IMRNNs/blob/main/checkpoints/validated/IMRNNS-LEGAL-ADAPTERS.md) |
| Contract evidence retrieval (ContractNLI) | Qwen3-Embedding-4B | 0.3528 → **0.4045** | [ContractNLI weights](https://huggingface.co/yashsaxena21/IMRNNs/blob/main/checkpoints/validated/imrnns-qwen3-embedding-4b-contractnli.pt) |
| Complex logical query retrieval (ComLQ) | Qwen3-Embedding-4B | 0.7064 → **0.8111** | [Logical queries adapter guide](https://huggingface.co/yashsaxena21/IMRNNs/blob/main/checkpoints/validated/IMRNNS-LOGICAL-QUERIES-ADAPTER.md) |

Each comparison uses identical frozen-encoder top-100 candidates for its
dataset. SciFact uses the official test set; the three Qwen3 adapters use
dataset-specific held-out splits, not official benchmark scores. See the
checkpoint guides for the full evaluation and inference settings.

## Where the adapter changes the ranking

These selected examples come from the official [BEIR SciFact test set](https://huggingface.co/datasets/BeIR/scifact-qrels).
Both methods rank the same 100 candidates retrieved from all 5,183 titles and
abstracts. Each rank is for the document marked relevant by SciFact.

| SciFact claim (paraphrased) | What the relevant paper covers | Frozen MiniLM → IMRNNs |
| --- | --- | ---: |
| Recombination hotspots in yeast gene promoters (294) | Maps meiotic DNA breaks in yeast (10874408) | Rank 12 → **rank 2** |
| Insulin use and severe kidney failure (644) | Studies diabetes treatments and severe kidney failure in a primary-care cohort (13619127) | Rank 28 → **rank 3** |
| Financial savings from optimized kidney paired donation (1185) | Studies how to optimize paired kidney donation, not the cost of shipping organs (16737210) | Rank 3 → **rank 1** |

The first two examples bring the judged evidence into the top ten. In the
paired-donation example, the matching study overtakes a paper on the cost of
shipping kidneys. These are illustrative wins, not the average effect or
claims that the papers prove the paraphrased statements. Across all 300 test
queries, nDCG@10 was **0.6451 → 0.6917**. See the
[SciFact paper](https://aclanthology.org/2020.emnlp-main.609/) for the source data
and the [reproduction script](https://github.com/YashSaxena21/IMRNNs/blob/main/examples/scifact_rank_changes.py)
to rerun these cases.

## Choose your path

| I want to… | Start here |
| --- | --- |
| Rank text with the released model | [Five-minute quick start](#five-minute-quick-start) |
| Understand why a document received its score | [Explain a retrieval decision](#explain-a-retrieval-decision) |
| Evaluate IMRNNs on my own labeled queries | [Retrieval evaluation notebook](https://github.com/YashSaxena21/IMRNNs/blob/main/examples/notebooks/evaluate_retrieval.ipynb) · [Open in Colab](https://colab.research.google.com/github/YashSaxena21/IMRNNs/blob/main/examples/notebooks/evaluate_retrieval.ipynb) |
| Use vectors from an existing retrieval system | [Rank existing embeddings](#rank-existing-embeddings) |
| Use IMRNNs in a PyTerrier pipeline | [PyTerrier integration](https://github.com/YashSaxena21/IMRNNs/blob/main/docs/pyterrier.md) |
| Download or load a checkpoint explicitly | [Checkpoint loading](#checkpoint-loading) |
| Train and evaluate an adapter | [Training and evaluation](#training-and-evaluation) |
| Share my trained model | [Contributing models](#contributing-models) |
| Use my own BEIR-format data | [Custom datasets](#custom-datasets) |
| Look up a command or Python API | [Reference](#reference) |

## Installation

For text and embedding ranking with the released checkpoint:

```bash
python -m pip install imrnns
```

On the [Hugging Face model page](https://huggingface.co/yashsaxena21/IMRNNs), choose
**Use this model → Libraries → IMRNNs** for a copyable CPU quickstart that loads
the SciFact checkpoint.

For training and BEIR evaluation:

```bash
python -m pip install "imrnns[train,eval]"
```

IMRNNs supports Python 3.10–3.12 and CPU inference. Set `device="cuda"` when a
CUDA-enabled PyTorch installation and compatible GPU are available. The first
text-ranking call downloads the pinned MiniLM encoder and the IMRNN checkpoint;
later calls use the local Hugging Face cache.

## Five-minute quick start

This walkthrough uses a genuine example from the
[BEIR SciFact corpus](https://huggingface.co/datasets/BeIR/scifact): claim
`130` and three official document titles. SciFact marks document `27768226` as
the relevant document in its
[test relevance judgments](https://huggingface.co/datasets/BeIR/scifact-qrels).

```python
from imrnns import IMRNNAdapter

CLAIM = (
    "Articles published in open access format are more likely to be cited "
    "than traditional journals."
)

DOCUMENTS = {
    "27768226": "Open Access Increases Citation Rate",
    "38180456": "Short-term medical service trips: a systematic review of the evidence.",
    "16979690": (
        "Effect on the quality of peer review of blinding reviewers and asking "
        "them to sign their reports: a randomized controlled trial."
    ),
}

adapter = IMRNNAdapter.from_pretrained(
    encoder="minilm",
    dataset="scifact",
    device="cpu",
)

results = adapter.rank(
    query=CLAIM,
    documents=list(DOCUMENTS.values()),
    document_ids=list(DOCUMENTS),
    top_k=3,
)

for result in results:
    print(
        result.rank,
        result.document_id,
        f"base={result.base_score:.4f}",
        f"adapted={result.adapted_score:.4f}",
        f"delta={result.score_delta:+.4f}",
        sep=" | ",
    )
```

Observed with the released checkpoint on CPU:

```text
1 | 27768226 | base=0.6616 | adapted=0.6380 | delta=-0.0236
2 | 38180456 | base=0.1311 | adapted=0.1115 | delta=-0.0196
3 | 16979690 | base=0.1331 | adapted=0.1096 | delta=-0.0235
```

The gold SciFact document is ranked first. Each `RetrievalResult` contains:

| Field | Meaning |
| --- | --- |
| `rank` | Position after IMRNN modulation |
| `index` | Original position in the supplied candidate list |
| `document_id` | Optional identifier supplied by your application |
| `text` | Original document text when using `rank()` |
| `base_score` | Frozen encoder's cosine score |
| `adapted_score` | Cosine score in the modulated embedding space |
| `score_delta` | `adapted_score - base_score` for that query-document pair |

A negative `score_delta` does not mean the ranking became worse. It means that
one pair's cosine score moved downward. Ranking quality depends on the relative
ordering across all candidates; the corpus-level metrics later in this README
measure that ordering directly.

## Explain a retrieval decision

Use `explain()` with the same SciFact claim and its top document:

```python
from pathlib import Path

explanation = adapter.explain(
    query=CLAIM,
    document=DOCUMENTS["27768226"],
    top_tokens=5,
)

print("query concepts:", explanation.query_tokens)
print("document concepts:", explanation.document_tokens)
print(
    f"base={explanation.base_score:.4f}",
    f"adapted={explanation.adapted_score:.4f}",
    f"delta={explanation.score_delta:+.4f}",
)

Path("imrnns-explanation.html").write_text(
    explanation.to_html(),
    encoding="utf-8",
)
```

Observed concept labels include `bibliography`, `access`, `author`, and
`citation` for the query, and `access` and `citation` for the document.
`RetrievalExplanation` also exposes the complete query and document modulation
vectors through `query_modulation` and `document_modulation`.

The concepts are nearest encoder-vocabulary directions obtained through a
Moore–Penrose back-projection. WordPiece fragments such as `##wall` can appear,
and these labels should be interpreted as inspection aids rather than causal
natural-language rationales. `explain()` scores a single pair, whereas
`rank()` can use feedback from several candidates, so their adapted scores can
differ slightly.

## Rank existing embeddings

`rank_embeddings()` accepts NumPy arrays, PyTorch tensors, or numeric Python
sequences. The following example derives real embeddings from the same SciFact
inputs instead of using random vectors:

```python
from sentence_transformers import SentenceTransformer

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BASE_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"

encoder = SentenceTransformer(
    BASE_MODEL,
    revision=BASE_REVISION,
    device="cpu",
)
query_embedding = encoder.encode(CLAIM, convert_to_numpy=True)
document_embeddings = encoder.encode(
    list(DOCUMENTS.values()),
    convert_to_numpy=True,
)

embedding_adapter = IMRNNAdapter.from_pretrained(
    encoder="minilm",
    dataset="scifact",
    device="cpu",
    load_encoder=False,
)

results = embedding_adapter.rank_embeddings(
    query_embedding=query_embedding,
    document_embeddings=document_embeddings,
    document_ids=list(DOCUMENTS),
    top_k=3,
)
```

This returns the same document order and scores as the text example because it
uses the same pinned encoder and input strings. In a production retrieval
system, replace these arrays with the vectors returned by your vector store.
The query and document dimensions must match the checkpoint's input dimension.

### Use a custom retrieval checkpoint

If you trained an adapter for another compatible encoder, load it without a
text encoder and pass vectors directly:

```python
custom_adapter = IMRNNAdapter.from_checkpoint(
    "./my-adapter.pt",
    encoder_model_name="my-organization/my-sentence-transformer",
    embedding_dim=768,
    load_encoder=False,
    device="cpu",
)

results = custom_adapter.rank_embeddings(
    query_embedding=query_vector,
    document_embeddings=document_vectors,
    document_ids=document_ids,
    top_k=10,
)
```

## Checkpoint loading

Use the table above to select a checkpoint. The MiniLM–SciFact adapter has a
built-in shortcut. To download it explicitly:

```bash
imrnns download --encoder minilm --dataset scifact
```

The equivalent Python helper is:

```python
from imrnns import download_checkpoint

downloaded = download_checkpoint(
    encoder="minilm",
    dataset="scifact",
)
print(downloaded.checkpoint_path)
```

Load a local copy directly:

```python
adapter = IMRNNAdapter.from_checkpoint(
    "./imrnns-minilm-scifact.pt",
    encoder="minilm",
    device="cpu",
)
```

For a Qwen3 adapter, download its exact filename from the Hugging Face model
repository. For example, to load the Complex Logical Queries adapter with
already-computed 2,560-dimensional embeddings:

```python
from imrnns import IMRNNAdapter

adapter = IMRNNAdapter.from_pretrained(
    repo_id="yashsaxena21/IMRNNs",
    filename="checkpoints/validated/imrnns-qwen3-embedding-4b-comlq.pt",
    load_encoder=False,
)
# Call adapter.rank_embeddings(query_vector, candidate_vectors, top_k=10).
```

Use the corresponding guide above for each checkpoint's pinned encoder,
query instruction and inference settings. To encode text with the adapter
instead, enable `load_encoder` and choose a device that can fit the base
model. For reproducible downloads, pass a Hugging Face commit hash as
`revision`. For offline execution after the files have been cached, pass
`local_files_only=True` and, if needed, the same `cache_dir` used during the
initial download.

## Training and evaluation

Install the optional dependencies before running this workflow:

```bash
python -m pip install "imrnns[train,eval]"
```

### One-command workflow

`imrnns run` downloads the BEIR dataset when necessary, builds the embedding
cache, mines dense hard negatives, trains the adapter, and evaluates the saved
checkpoint:

```bash
imrnns run \
  --encoder minilm \
  --dataset scifact \
  --datasets-dir ./datasets \
  --cache-dir ./cache/minilm-scifact \
  --output-dir ./checkpoints \
  --device cpu
```

The trained checkpoint is written to
`./checkpoints/imrnns-minilm-scifact.pt`, and the command prints a JSON report
containing the training history, base metrics, adapted metrics, metric deltas,
and the all-metrics pass indicator.

### Run each stage separately

Build a reusable embedding and hard-negative cache:

```bash
imrnns cache \
  --encoder minilm \
  --dataset scifact \
  --datasets-dir ./datasets \
  --cache-dir ./cache/minilm-scifact \
  --device cpu
```

Train from that cache:

```bash
imrnns train \
  --encoder minilm \
  --dataset scifact \
  --datasets-dir ./datasets \
  --cache-dir ./cache/minilm-scifact \
  --output-dir ./checkpoints \
  --device cpu
```

Evaluate the saved adapter against the frozen base retriever:

```bash
imrnns evaluate \
  --encoder minilm \
  --dataset scifact \
  --datasets-dir ./datasets \
  --cache-dir ./cache/minilm-scifact \
  --checkpoint ./checkpoints/imrnns-minilm-scifact.pt \
  --device cpu
```

The evaluation output includes `base_metrics`, adapted `metrics`,
`metric_delta`, and `beats_base_all_metrics`. The final field is true only when
every adapted metric is strictly greater than its corresponding base metric.

### Default training configuration

| Setting | Default |
| --- | --- |
| Projector | Same-dimensional, identity initialized |
| Hypernetwork hidden dimension | 128 |
| Dropout | 0 |
| Positive document | Highest-relevance document per query |
| Negatives | 63 dense hard negatives from the base top 100 |
| Objective | Improvement-margin loss, margin `0.05` |
| Optimizer | Adam |
| Learning rate / weight decay | `1e-4` / `1e-5` |
| Batch size | 32 |
| Maximum epochs / patience | 30 / 7 |
| Seed | 42 |

Use `imrnns train --help` or `imrnns run --help` to inspect and override the
available hyperparameters.

## Contributing models

Share a trained IMRNNs checkpoint with one command (requires `imrnns>=0.3.0`):

```bash
python -m pip install --upgrade imrnns
imrnns upload ./checkpoints/imrnns-minilm-scifact.pt
```

The command checks the checkpoint, reads its training metadata, generates a model
card with your attribution, and opens a pull request in the official Hugging Face
repository. It prints your submission link and a ready-to-copy loading example.
First-time contributors need a Hugging Face account and a personal write token;
the command prompts for login in an interactive terminal and reuses it later.
No GitHub clone, fork, or separate model repository is needed.

Train, evaluate, and submit together:

```bash
imrnns run --encoder minilm --dataset scifact --output-dir ./checkpoints --upload
```

`imrnns train --upload` also works with a prepared cache. If uploading fails, the
trained checkpoint stays saved: retry `imrnns upload <checkpoint>` without
retraining. Retries reuse an existing open submission or identify an accepted one.

Preview locally with `imrnns upload <checkpoint> --dry-run`. Use `--name` for a
custom name and `--json` for machine-readable output. The saved model license is preserved; otherwise the default is
CC BY 4.0. Use `--license <hub-license-id>` when other terms apply. See the
[contribution guide](https://github.com/YashSaxena21/IMRNNs/blob/main/CONTRIBUTING.md)
for licensing, authentication, automated jobs, Python uploads, and review details.

After review, accepted models appear in the
[community model directory](https://huggingface.co/yashsaxena21/IMRNNs/tree/main/community).
The printed loading example also works before acceptance by specifying the
uploaded revision. Its structure is:

```python
from imrnns import IMRNNAdapter

adapter = IMRNNAdapter.from_pretrained(
    repo_id="yashsaxena21/IMRNNs",
    filename="community/CONTRIBUTOR/MODEL/HASH/model.pt",
    revision="COMMIT_FROM_UPLOAD_OUTPUT",
)
```

Replace the placeholders with the values returned by your upload. The checkpoint
provides its base encoder configuration automatically. Pass `load_encoder=False`
for existing embeddings, `token=` for private repositories, or
`local_files_only=True` after downloading once for offline use.

For Python submissions, call `upload_checkpoint(checkpoint_path)` from `imrnns`
using a saved login or `HF_TOKEN`; the returned dictionary contains `pr_url`,
`revision`, `filename`, and `load_example`. Python callers do not receive login
prompts unless they pass `interactive=True`.

GitHub accepts code, documentation, and hosted-model links through the
[contribution guide](https://github.com/YashSaxena21/IMRNNs/blob/main/CONTRIBUTING.md).
PyPI distributes the library; the same upload command handles model sharing for
users who installed it from PyPI.

## Custom datasets

IMRNNs accepts a local dataset in the standard BEIR layout:

```text
my_dataset/
├── corpus.jsonl
├── queries.jsonl
└── qrels/
    ├── train.tsv
    └── test.tsv
```

Minimal records using the same SciFact example look like this:

```json
{"_id":"27768226","title":"Open Access Increases Citation Rate","text":"Scientific abstract text goes here."}
```

```json
{"_id":"130","text":"Articles published in open access format are more likely to be cited than traditional journals."}
```

```text
query-id	corpus-id	score
130	27768226	1
```

Load and inspect a split in Python:

```python
from imrnns import IMRNNDataset

dataset = IMRNNDataset.from_beir_directory(
    "./my_dataset",
    split="test",
)
print(len(dataset.corpus), len(dataset.queries), len(dataset.qrels))
```

Use `--dataset-path ./my_dataset` instead of `--dataset scifact` with the
training commands. When official train and test qrels exist, IMRNNs reserves
15% of the training queries for validation and keeps the test set untouched. A
dataset with one qrels split uses a deterministic 70/15/15 partition.

## Encoders

The built-in encoder aliases can be used when caching and training:

| Alias | SentenceTransformers model | Dimension |
| --- | --- | ---: |
| `minilm` | `sentence-transformers/all-MiniLM-L6-v2` | 384 |
| `e5` | `intfloat/e5-large-v2` | 1024 |
| `mpnet` | `sentence-transformers/all-mpnet-base-v2` | 768 |

Only the MiniLM–SciFact adapter is distributed as a ready-to-use checkpoint.
The other aliases are available for creating your own caches and checkpoints.

For another SentenceTransformers encoder, provide its model name and dimension:

```bash
imrnns run \
  --encoder-model-name my-organization/my-model \
  --embedding-dim 768 \
  --encoder-revision COMMIT_HASH \
  --dataset-path ./my_dataset \
  --cache-dir ./cache/custom-model \
  --output-dir ./checkpoints
```

Use `--query-prefix` and `--passage-prefix` when required by the selected
encoder. Reuse the identical model, revision, prefixes, and embedding dimension
when loading its checkpoint.

## Published checkpoint evaluation

The released MiniLM–SciFact checkpoint was evaluated on the complete official
300-query SciFact test set. Base and adapted retrieval use the same top-100
candidate sets.

| Metric | What it measures | Base MiniLM | IMRNN |
| --- | --- | ---: | ---: |
| nDCG@10 | Quality and ordering of the first ten results | 0.64508 | **0.69166** |
| Recall@10 | Relevant documents found in the first ten results | 0.78333 | **0.84333** |
| MRR@10 | How early the first relevant document appears | 0.60472 | **0.64800** |

The [training study](https://github.com/YashSaxena21/IMRNNs/blob/main/TRAINING_STUDY.md)
contains dataset splits, configuration, additional datasets, and metric deltas.

## Reference

### Command-line interface

| Command | Purpose |
| --- | --- |
| `imrnns info` | Show the package version, release checkpoint, recipe, and supported encoders |
| `imrnns download` | Download a release checkpoint or a community checkpoint with `--filename` |
| `imrnns upload <checkpoint>` | Submit weights, a generated model card, and metadata for community review |
| `imrnns list-assets` | List cached embeddings and local or repository checkpoints |
| `imrnns cache` | Download/load data, encode it, and mine dense hard negatives |
| `imrnns train` | Train an adapter from a compatible cache; optionally submit it with `--upload` |
| `imrnns evaluate` | Compare a checkpoint with its frozen base retriever |
| `imrnns run` | Execute cache, train, and evaluate stages; optionally submit with `--upload` |

Run `imrnns <command> --help` for every available option.

### Public Python API

| API | Purpose |
| --- | --- |
| `IMRNNAdapter.from_pretrained()` | Load a release or community adapter from Hugging Face |
| `IMRNNAdapter.from_checkpoint()` | Load a local adapter checkpoint |
| `IMRNNAdapter.rank()` | Encode and rank text documents |
| `IMRNNAdapter.rank_embeddings()` | Rank existing document vectors |
| `IMRNNAdapter.explain()` | Inspect score changes, modulation vectors, and vocabulary concepts |
| `RetrievalExplanation.to_html()` | Render a dependency-free HTML explanation fragment |
| `download_checkpoint()` | Download a release or community checkpoint without constructing an adapter |
| `upload_checkpoint()` | Submit a checkpoint and generated model card in one Hugging Face pull request |
| `get_download_count()` | Read the public Hugging Face download count |
| `IMRNNDataset.from_beir_directory()` | Load and validate a local BEIR split |
| `cache_embeddings()` | Build a training cache programmatically |
| `train()` | Train, save, and evaluate an adapter programmatically |
| `evaluate()` | Evaluate a saved adapter programmatically |
| `run()` | Execute the complete programmatic workflow |

The package also exports `IMRNN`, `ModelConfig`, `EncoderSpec`,
`RetrievalResult`, `RetrievalExplanation`, and `TokenAttribution` for advanced
integration.

## Troubleshooting

| Problem | Resolution |
| --- | --- |
| `BEIR download support requires...` | Install `imrnns[train,eval]` |
| No released checkpoint for an encoder/dataset | Use `minilm` with `scifact`, or train a compatible checkpoint |
| Embedding-dimension error | Use vectors from the checkpoint's exact base encoder and dimension |
| Offline loading fails | Download once, then reuse the same `cache_dir` with `local_files_only=True` |
| A pair has a negative `score_delta` | Compare the full adapted ordering; a pairwise score change is not a ranking metric |
| Explanation tokens look fragmented | They are encoder-vocabulary directions and can include WordPiece fragments |
| Cache incompatibility error | Rebuild the cache with the same dataset, encoder revision, seed, and negative count |
| Upload needs authentication | Use the interactive login prompt, `hf auth login`, or `HF_TOKEN` in automated jobs |
| Upload fails after training | Retry `imrnns upload <saved-checkpoint>`; the completed training is preserved |
| Community model is not on the main branch yet | Use the complete loading example and revision printed by the upload command |

## Development

```bash
git clone https://github.com/YashSaxena21/IMRNNs.git
cd IMRNNs
python -m pip install -e ".[dev]"
pytest
ruff check src tests scripts examples
python -m build
twine check dist/*
```

Bug reports, feature proposals, and focused pull requests are welcome through
[GitHub Issues](https://github.com/YashSaxena21/IMRNNs/issues) and
[GitHub Pull Requests](https://github.com/YashSaxena21/IMRNNs/pulls).
See [CONTRIBUTING.md](https://github.com/YashSaxena21/IMRNNs/blob/main/CONTRIBUTING.md)
for model submissions and contribution requirements.

## Citation

If IMRNNs supports your research, please cite the EACL 2026 paper:

```bibtex
@inproceedings{saxena-etal-2026-imrnns,
  title = {{IMRNN}s: An Efficient Method for Interpretable Dense Retrieval via Embedding Modulation},
  author = {Saxena, Yash and Padia, Ankur and Gunaratna, Kalpa and Gaur, Manas},
  booktitle = {Findings of the Association for Computational Linguistics: EACL 2026},
  year = {2026},
  pages = {6324--6337},
  doi = {10.18653/v1/2026.findings-eacl.333},
  url = {https://aclanthology.org/2026.findings-eacl.333/}
}
```

## Authors and acknowledgments

IMRNNs is authored by Yash Saxena, Ankur Padia, Kalpa Gunaratna, and Manas
Gaur. Visit
[Yash Saxena's portfolio](https://yashsaxena21.github.io/Portfolio/) for
additional projects and publications. This work is associated with UMBC and the KAI² Lab.

## License

The code, scripts, documentation, and checkpoints are available under the
[Creative Commons Attribution 4.0 International License](https://github.com/YashSaxena21/IMRNNs/blob/main/LICENSE).
Attribution requirements are documented in
[ATTRIBUTION.md](https://github.com/YashSaxena21/IMRNNs/blob/main/ATTRIBUTION.md).
Community models use the license and contributor attribution stated in their
individual model cards.
