"""Compare frozen cosine and IMRNNs on the same candidates in PyTerrier."""

import argparse

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from torch.nn.functional import normalize

from imrnns import IMRNNAdapter
from imrnns.pyterrier import IMRNNTransformer

REPO = "yashsaxena21/IMRNNs"
COMLQ_CHECKPOINT = "checkpoints/validated/imrnns-qwen3-embedding-4b-comlq.pt"
COMLQ_REVISION = "5cf2132abc99cad020ac570b19d031efec650f2b"
COMLQ_TASK = (
    "Given a question with one or more logical conditions, retrieve passages "
    "providing evidence for its answer. Pay attention to conjunction, "
    "disjunction, and exclusion."
)
SCIFACT = (
    "Articles published in open access format are more likely to be cited than traditional journals.",
    {
        "27768226": "Open Access Increases Citation Rate",
        "38180456": "Short-term medical service trips: a systematic review of the evidence.",
        "16979690": "Effect on the quality of peer review of blinding reviewers and asking "
        "them to sign their reports: a randomized controlled trial.",
    },
)
LOGICAL_QUERY = (
    "Which drinks contain tea but no dairy?",
    {
        "green-tea": "The iced green tea is brewed with water and contains no milk.",
        "chai-latte": "The chai latte contains black tea and milk.",
        "orange-juice": "The orange juice contains neither tea nor dairy.",
    },
)


def compare(adapter: IMRNNAdapter, encoder: SentenceTransformer, query: str, passages: dict[str, str]) -> pd.DataFrame:
    """Use one query vector and the same passage vectors in both rankings."""
    spec = adapter.encoder_spec
    if spec is None:
        raise ValueError("This example requires checkpoint metadata for the frozen encoder.")
    with torch.inference_mode():
        query_vec = encoder.encode(
            [spec.query_prefix + query], batch_size=12, convert_to_tensor=True, show_progress_bar=False
        )[0]
        doc_vecs = encoder.encode(
            [spec.passage_prefix + text for text in passages.values()],
            batch_size=12, convert_to_tensor=True, show_progress_bar=False,
        )
        query_vec = normalize(query_vec.cpu().float(), dim=0)
        doc_vecs = normalize(doc_vecs.cpu().float(), dim=-1)
        scores = (doc_vecs @ query_vec).tolist()
    frame = pd.DataFrame({
        "qid": ["example"] * len(passages),
        "docno": list(passages),
        "query_vec": [query_vec.numpy()] * len(passages),
        "doc_vec": list(doc_vecs.numpy()),
        "score": scores,
        "text": list(passages.values()),
    })
    frame = frame.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    frame["frozen_rank"] = frame.index + 1
    ranked = IMRNNTransformer(adapter).transform(frame)
    return ranked.assign(adapted_rank=ranked["rank"] + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["scifact", "comlq"], help="SciFact CPU check or ComLQ adapter walkthrough.")
    args = parser.parse_args()
    if args.dataset == "scifact":
        adapter = IMRNNAdapter.from_pretrained(
            repo_id=REPO, encoder="minilm", dataset="scifact", device="cpu"
        )
        question, passages = SCIFACT
        encoder = adapter.encoder
        if encoder is None:
            raise RuntimeError("The SciFact checkpoint did not load a text encoder.")
    else:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("The ComLQ walkthrough uses a BF16-capable NVIDIA GPU and CUDA-enabled PyTorch.")
        adapter = IMRNNAdapter.from_pretrained(
            repo_id=REPO, filename=COMLQ_CHECKPOINT, load_encoder=False, device="cuda"
        )
        spec = adapter.encoder_spec
        if spec is None or (
            spec.model_name, spec.revision, spec.embedding_dim, spec.query_prefix, spec.passage_prefix
        ) != ("Qwen/Qwen3-Embedding-4B", COMLQ_REVISION, 2560, f"Instruct: {COMLQ_TASK}\nQuery: ", ""):
            raise ValueError("The checkpoint metadata does not match the ComLQ encoder recipe.")
        encoder = SentenceTransformer(
            spec.model_name,
            revision=spec.revision,
            device="cuda",
            model_kwargs={"torch_dtype": torch.bfloat16, "attn_implementation": "sdpa"},
            tokenizer_kwargs={"padding_side": "left"},
        )
        encoder.max_seq_length = 512
        encoder.eval()
        question, passages = LOGICAL_QUERY

    ranked = compare(adapter, encoder, question, passages)
    print(question)
    print(ranked[["frozen_rank", "adapted_rank", "docno", "base_score", "score", "text"]].to_string(index=False))


if __name__ == "__main__":
    main()
