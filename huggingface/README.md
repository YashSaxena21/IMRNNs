---
language:
  - en
library_name: imrnns
tags:
  - dense-retrieval
  - information-retrieval
  - semantic-search
  - embedding-adapters
  - retriever-adaptation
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

# IMRNNs: Interpretable adapters for dense retrieval

[**PyPI package**](https://pypi.org/project/imrnns/) ·
[GitHub documentation](https://github.com/YashSaxena21/IMRNNs#readme) ·
[Project website](https://yashsaxena21.github.io/IMRNNs-web/) ·
[Findings of EACL 2026 paper](https://aclanthology.org/2026.findings-eacl.333/)

<p align="center">
  <img src="https://huggingface.co/yashsaxena21/IMRNNs/resolve/main/assets/brand/compact/imrnns-72x36.png" width="72" height="36" alt="IMRNNs">
  <img src="https://huggingface.co/yashsaxena21/IMRNNs/resolve/main/assets/brand/compact/umbc-72x36.png" width="72" height="36" alt="University of Maryland, Baltimore County">
  <img src="https://huggingface.co/yashsaxena21/IMRNNs/resolve/main/assets/brand/compact/kai2-72x36.png" width="72" height="36" alt="KAI² Lab">
  <img src="https://huggingface.co/yashsaxena21/IMRNNs/resolve/main/assets/brand/compact/eacl-72x36.png" width="72" height="36" alt="EACL 2026">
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
| Scientific claim retrieval (SciFact) | MiniLM | 0.6451 → **0.6917** | [CPU quickstart](#rank-scifact-documents) |
| Contract clause retrieval (CUAD) | Qwen3-Embedding-4B | 0.4049 → **0.5630** | [Legal adapter guide](https://huggingface.co/yashsaxena21/IMRNNs/blob/main/checkpoints/validated/IMRNNS-LEGAL-ADAPTERS.md) |
| Contract evidence retrieval (ContractNLI) | Qwen3-Embedding-4B | 0.3528 → **0.4045** | [ContractNLI weights](https://huggingface.co/yashsaxena21/IMRNNs/blob/main/checkpoints/validated/imrnns-qwen3-embedding-4b-contractnli.pt) |
| Complex logical query retrieval (ComLQ) | Qwen3-Embedding-4B | 0.7064 → **0.8111** | [Logical queries adapter guide](https://huggingface.co/yashsaxena21/IMRNNs/blob/main/checkpoints/validated/IMRNNS-LOGICAL-QUERIES-ADAPTER.md) |

Each comparison uses identical frozen-encoder top-100 candidates for its
dataset. SciFact uses the official test set; the three Qwen3 adapters use
dataset-specific held-out splits, not official benchmark scores. See the
checkpoint guides for the full evaluation and inference settings.

## Where the adapter changes the ranking

In these selected held-out cases, IMRNNs and frozen cosine scored the same
100 candidates. The ranks below are for the first item judged relevant.
Question and evidence topics are paraphrased.

| Adapter and example | Evidence moved up | Frozen → IMRNNs |
| --- | --- | ---: |
| **SciFact**: Do yeast gene promoters contain recombination hotspots? | A study that maps meiotic DNA breaks across the yeast genome. | Rank 12 → **rank 2** |
| **CUAD**: Does a co-branding agreement restrict assignment? | The contract's clause governing assignment of the agreement. | Rank 66 → **rank 2** |
| **ContractNLI**: Does an NDA give the recipient any rights to the confidential information? | The model NDA clause that addresses whether those rights are granted. | Rank 34 → **rank 2** |
| **ComLQ**: What makes internetworking work, excluding the devices that join networks? | A passage that distinguishes addressing and packet protocols from the connecting devices. | Rank 4 → **rank 1** |

[SciFact](https://huggingface.co/datasets/BeIR/scifact-qrels) uses the official
test set with MiniLM. The Qwen3-Embedding-4B cases use the held-out splits
described in their checkpoint guides above. These individual cases are examples,
not average gains. The table above reports the full held-out comparisons.

[Reproduce the SciFact example](https://github.com/YashSaxena21/IMRNNs/blob/main/examples/scifact_rank_changes.py).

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
