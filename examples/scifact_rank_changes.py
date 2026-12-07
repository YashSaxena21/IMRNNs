"""Reproduce the README's selected rank changes from an unpacked BEIR SciFact directory.

Usage: python examples/scifact_rank_changes.py /path/to/scifact [--device cpu]
"""

import argparse

import torch
import torch.nn.functional as F

from imrnns import IMRNNAdapter, load_beir_directory
from imrnns.caching import _document_text, _query_text
from imrnns.evaluation import compute_ndcg

CASES = {"294": "10874408", "644": "13619127", "1185": "16737210"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Unpacked SciFact BEIR directory with qrels/test.tsv")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    dataset = load_beir_directory(args.dataset, split="test")
    adapter = IMRNNAdapter.from_pretrained(
        encoder="minilm",
        dataset="scifact",
        revision="0e798a9289da046533a3f666a6cdeb6e59815681",
        device=args.device,
    )
    spec = adapter.encoder_spec
    assert spec is not None and adapter.encoder is not None
    doc_ids = sorted(dataset.corpus)
    document_texts = [_document_text(dataset.corpus[doc_id], spec) for doc_id in doc_ids]
    query_texts = [_query_text(dataset.queries[qid], spec) for qid in CASES]
    with torch.inference_mode():
        vectors = adapter.encoder.encode(
            document_texts, batch_size=64, convert_to_tensor=True, show_progress_bar=True
        ).float()
        queries = adapter.encoder.encode(
            query_texts, batch_size=64, convert_to_tensor=True, show_progress_bar=False
        ).float()
        unit_documents = F.normalize(vectors, dim=-1)
        print("query  evidence  cosine rank  IMRNNs rank  cosine nDCG@10  IMRNNs nDCG@10")
        for (qid, evidence_id), query in zip(CASES.items(), queries):
            qrels = dataset.qrels[qid]
            assert qrels[evidence_id] > 0
            indices = (unit_documents @ F.normalize(query, dim=0)).topk(100).indices
            candidates = [doc_ids[i] for i in indices.tolist()]
            ranking = adapter.rank_embeddings(
                query, vectors[indices], document_ids=candidates, top_k=100
            )
            adapted = [result.document_id for result in ranking if result.document_id is not None]
            print(
                qid, evidence_id, candidates.index(evidence_id) + 1, adapted.index(evidence_id) + 1,
                f"{compute_ndcg(candidates, qrels):.5f}", f"{compute_ndcg(adapted, qrels):.5f}",
                sep="  ",
            )


if __name__ == "__main__":
    main()
