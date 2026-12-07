---
language:
  - en
library_name: imrnns
tags:
  - dense-retrieval
  - information-retrieval
  - semantic-search
  - embedding-adapters
  - document-reranking
  - interpretability
  - retrieval-augmented-generation
  - legal-rag
  - logical-queries
  - comlq
  - contractnli
  - beir
  - pytorch
pipeline_tag: sentence-similarity
base_model:
  - sentence-transformers/all-MiniLM-L6-v2
  - Qwen/Qwen3-Embedding-4B
base_model_relation: adapter
datasets:
  - BeIR/scifact
  - theatticusproject/cuad
license: cc-by-4.0
---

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
  <a href="https://github.com/YashSaxena21/IMRNNs#readme">GitHub documentation</a>
  · <a href="https://yashsaxena21.github.io/IMRNNs-web/">Project website</a>
</p>

IMRNNs is a Python package for **semantic search and retrieval-augmented generation (RAG)**.
Start with candidates from an existing dense retriever. The adapter refines the
query embedding using the candidate set and adjusts each document embedding
for the query, then reranks the candidates by cosine similarity. The embedding
model stays frozen; there is no extra cross-encoder stage. You can compare
the original and adapted scores and inspect which vocabulary concepts align
with the learned changes.

## Choose a checkpoint

| Task | Frozen encoder | Held-out nDCG@10, base → adapted | Get started |
| --- | --- | ---: | --- |
| Scientific claim retrieval (SciFact) | MiniLM | 0.6451 → **0.6917** | [CPU quickstart](#rank-scifact-documents) |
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
| Recombination hotspots in yeast gene promoters (294) | Maps meiotic DNA breaks in yeast (10874408) | #12 → **#2** |
| Insulin use and severe kidney failure (644) | Studies diabetes treatments and severe kidney failure in a primary-care cohort (13619127) | #28 → **#3** |
| Financial savings from optimized kidney paired donation (1185) | Studies how to optimize paired kidney donation, not the cost of shipping organs (16737210) | #3 → **#1** |

The first two examples bring the judged evidence into the top ten. In the
paired-donation example, the matching study overtakes a paper on the cost of
shipping kidneys. These are illustrative wins, not the average effect or
claims that the papers prove the paraphrased statements. Across all 300 test
queries, nDCG@10 was **0.6451 → 0.6917**. See the
[SciFact paper](https://aclanthology.org/2020.emnlp-main.609/) for the source data
and the [reproduction script](https://github.com/YashSaxena21/IMRNNs/blob/main/examples/scifact_rank_changes.py)
to rerun these cases.

## Installation

```bash
python -m pip install imrnns
```

## Rank SciFact documents

This executable example uses claim `130` and three genuine document titles
from the [BEIR SciFact corpus](https://huggingface.co/datasets/BeIR/scifact).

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
    repo_id="yashsaxena21/IMRNNs",
    device="cpu",
)

ranked_documents = adapter.rank(
    query=CLAIM,
    documents=list(DOCUMENTS.values()),
    document_ids=list(DOCUMENTS),
    top_k=3,
)

for item in ranked_documents:
    print(
        item.rank,
        item.document_id,
        item.base_score,
        item.adapted_score,
        item.score_delta,
    )
```

Each returned item contains its new rank, original input position, optional
document ID and text, frozen-encoder score, modulated score, and score change.

## Explain a retrieval decision

Use the same claim and document to inspect vocabulary-level concepts and the
query/document modulation vectors:

```python
from pathlib import Path

explanation = adapter.explain(
    query=CLAIM,
    document=DOCUMENTS["27768226"],
    top_tokens=5,
)

print(explanation.top_query_tokens)
print(explanation.top_document_tokens)
print(explanation.query_modulation)
print(explanation.document_modulation)

Path("imrnns-explanation.html").write_text(
    explanation.to_html(),
    encoding="utf-8",
)
```

Vocabulary concepts are inspection aids derived through a Moore–Penrose
back-projection. They can contain WordPiece fragments and should not be treated
as causal natural-language rationales.

## Rank existing embeddings

Use vectors produced by the checkpoint's pinned MiniLM encoder:

```python
from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    revision="c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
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
    load_encoder=False,
    device="cpu",
)

ranked_documents = embedding_adapter.rank_embeddings(
    query_embedding=query_embedding,
    document_embeddings=document_embeddings,
    document_ids=list(DOCUMENTS),
    top_k=3,
)
```

NumPy arrays, PyTorch tensors, and numeric Python sequences are accepted. The
embedding dimension and base encoder must match the adapter checkpoint.

## Share your trained model

Contribute your own compatible adapter with `imrnns>=0.3.0`:

```bash
python -m pip install --upgrade imrnns
imrnns upload ./checkpoints/imrnns-minilm-scifact.pt
```

The command reads your checkpoint metadata, prepares a model card, credits your
Hugging Face account, and opens a pull request here. On first use in an interactive
terminal, it prompts for a personal write token if you are not already signed in.
It returns a submission link and a complete loading example. Maintainers review
the submission before it appears in the
[community directory](https://huggingface.co/yashsaxena21/IMRNNs/tree/main/community).
Use the printed revision to load it while review is pending.

You can also train and submit in one workflow:

```bash
python -m pip install --upgrade "imrnns[train,eval]"
imrnns run --encoder minilm --dataset scifact --output-dir ./checkpoints --upload
```

Use `--dataset-path ./my_dataset` for your own BEIR-format dataset. Preview an
upload with `imrnns upload <checkpoint> --dry-run`. The saved model license is
preserved; otherwise CC BY 4.0 is the default. Specify `--license` when other terms
apply. For login, licensing, Python uploads, and contribution details, see the
[contribution guide](https://github.com/YashSaxena21/IMRNNs/blob/main/CONTRIBUTING.md).

## Load a Qwen3 adapter

Use the checkpoint filename for the domain you want. This example downloads
only the ComLQ adapter and works with precomputed embeddings:

```python
from imrnns import IMRNNAdapter

adapter = IMRNNAdapter.from_pretrained(
    repo_id="yashsaxena21/IMRNNs",
    filename="checkpoints/validated/imrnns-qwen3-embedding-4b-comlq.pt",
    load_encoder=False,
)
# Call adapter.rank_embeddings(query_vector, candidate_vectors, top_k=10).
```

## Model details and limitations

IMRNNs adapters are not standalone embedding models. Use the pinned encoder
for the checkpoint you choose. MiniLM uses 384-dimensional vectors; the
Qwen3 adapters use 2,560-dimensional vectors. The lightweight SciFact
quickstart runs on CPU. For Qwen3 text inference, choose hardware that can fit
the separate 4B encoder, or pass existing embeddings with `load_encoder=False`.

The adapters rank the candidates you supply. They cannot recover documents the
first retrieval stage did not return, and their benchmark gains do not
establish transfer to a different domain or a production corpus. The legal
adapters retrieve clauses; they do not give legal advice.

To train your own adapter or run the evaluation CLI, see the
[GitHub training guide](https://github.com/YashSaxena21/IMRNNs#training-and-evaluation).

## Citation

```bibtex
@inproceedings{saxena-etal-2026-imrnns,
  title = "{IMRNN}s: An Efficient Method for Interpretable Dense Retrieval via Embedding Modulation",
  author = "Saxena, Yash and Padia, Ankur and Gunaratna, Kalpa and Gaur, Manas",
  booktitle = "Findings of the Association for Computational Linguistics: EACL 2026",
  year = "2026",
  pages = "6324--6337",
  doi = "10.18653/v1/2026.findings-eacl.333",
  url = "https://aclanthology.org/2026.findings-eacl.333/"
}
```

## License

The code, scripts, documentation, and checkpoints are licensed under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
Please preserve the attribution and citation information when redistributing
this work.
Community models use the license and contributor attribution stated in their
individual model cards.
