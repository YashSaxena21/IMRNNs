# IMRNNs with PyTerrier

IMRNNs is a dense retrieval adapter. Use it on the candidate passages returned by a frozen dense retriever in PyTerrier. It adjusts query and passage representations together, then scores those candidates in the adapted space. The base encoder and index stay unchanged.

## Complex logical queries

The [ComLQ checkpoint](https://huggingface.co/yashsaxena21/IMRNNs/blob/main/checkpoints/validated/IMRNNS-LOGICAL-QUERIES-ADAPTER.md) pairs IMRNNs with Qwen3-Embedding-4B for queries with conditions such as *include A and B, but exclude C*.

| Method | nDCG@10 |
| --- | ---: |
| Frozen Qwen3-Embedding-4B cosine | 0.7064 |
| Qwen3-Embedding-4B + IMRNNs | **0.8111** |

Both methods scored the same frozen retriever's top-100 candidates for each of 415 queries in a custom held-out split. These are the checkpoint evaluation results, not ComLQ's official zero-shot scores. The walkthrough below uses three illustrative passages to show the pipeline; it does not recreate the benchmark.

## Run the example

With PyTerrier already installed, install IMRNNs:

```bash
python -m pip install imrnns
```

From a checkout of this repository, run the [walkthrough](../examples/pyterrier_retrieval.py):

```bash
# Quick CPU check with the MiniLM/SciFact checkpoint and three document titles
python examples/pyterrier_retrieval.py scifact

# ComLQ adapter and Qwen3-Embedding-4B (BF16-capable NVIDIA GPU)
python examples/pyterrier_retrieval.py comlq
```

The first run downloads the selected checkpoint and encoder. The ComLQ walkthrough uses the evaluation's pinned encoder revision, query instruction, BF16, left padding, and 512-token cap. The script prints frozen and adapted ranks on the same candidates. For full evaluation on your own prepared test split, use the [ComLQ evaluation recipe](https://huggingface.co/yashsaxena21/IMRNNs/blob/main/checkpoints/validated/IMRNNS-LOGICAL-QUERIES-ADAPTER.md#run-with-the-evaluation-encoder-settings).

## Use an existing dense index

```python
from imrnns import IMRNNAdapter
from imrnns.pyterrier import IMRNNTransformer

adapter = IMRNNAdapter.from_pretrained(
    repo_id="yashsaxena21/IMRNNs",
    filename="checkpoints/validated/imrnns-qwen3-embedding-4b-comlq.pt",
    load_encoder=False,
)

adapt = IMRNNTransformer(adapter)
# candidate_frame is your PyTerrier results with the vectors attached.
adapted_results = adapt.transform(candidate_frame)
```

The input is a PyTerrier results frame with one row per query–candidate pair:

| Column | Meaning |
| --- | --- |
| `qid` | Query ID |
| `docno` | Passage or document ID, unique within the query |
| `query_vec` | One-dimensional query embedding, identical for each row of the query |
| `doc_vec` | One-dimensional embedding for this candidate |

Use the same encoder revision, query instruction, and text preprocessing as the checkpoint. With existing vectors, the transformer does not encode text or fetch documents. It writes adapted cosine similarity to `score` and zero-based PyTerrier order to `rank`; `base_score` holds the frozen cosine similarity, and an existing input `score` is preserved as `upstream_score`.

In a pipeline, attach vectors from your index before composing the adapter with the PyTerrier `>>` operator. Keep the same candidate set when comparing the frozen and adapted pipelines with `pt.Experiment`. IMRNNs cannot recover passages absent from the candidate set.

[IMRNNs paper](https://aclanthology.org/2026.findings-eacl.333/) · [PyTerrier dense retrieval documentation](https://pyterrier.readthedocs.io/en/stable/ext/pyterrier-dr/index.html) · [IMRNNs checkpoints](https://huggingface.co/yashsaxena21/IMRNNs)
