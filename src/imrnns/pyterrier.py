"""Use IMRNNs with candidate embeddings in a PyTerrier pipeline."""

from __future__ import annotations

from typing import Any

try:
    import pyterrier as pt
except ModuleNotFoundError as exc:
    if exc.name != "pyterrier":
        raise
    raise ImportError(
        "The IMRNNs PyTerrier integration requires PyTerrier. Install it with 'pip install pyterrier'."
    ) from exc

import numpy as np
import pandas as pd
import torch

from .adapter import IMRNNAdapter

__all__ = ["IMRNNTransformer"]


def _vector(value: Any, column: str) -> np.ndarray:
    try:
        if isinstance(value, torch.Tensor):
            if value.is_complex():
                raise TypeError("Expected a real tensor.")
            array = value.detach().to(device="cpu", dtype=torch.float32).numpy()
        else:
            array = np.asarray(value)
            if array.dtype.kind not in "fiu":
                raise TypeError("Expected a real numeric array.")
            array = array.astype(np.float32, copy=False)
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"{column} must contain real numeric embedding vectors.") from exc
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError(f"{column} must contain non-empty, finite, one-dimensional vectors.")
    return array


class IMRNNTransformer(pt.Transformer):
    """Apply a loaded IMRNNs retrieval adapter to PyTerrier candidates.

    Each candidate row supplies `qid`, `docno`, `query_vec` and `doc_vec`.
    Provide unique document IDs and a consistent query vector within each query.
    The same frozen encoder and preprocessing used by the adapter checkpoint
    must produce both kinds of vector. The transformer does not encode text,
    train the adapter, search an index, or change the candidate set.

    The output `score` is the adapted cosine similarity and `rank` is the
    PyTerrier rank (zero-based by default). `base_score` holds the frozen
    cosine similarity. If supplied, the original `score` is saved in
    `upstream_score` unless that column already exists. Other columns are kept.
    """

    def __init__(self, adapter: IMRNNAdapter) -> None:
        super().__init__()
        self.adapter = adapter

    def transform(self, inp: pd.DataFrame) -> pd.DataFrame:
        required = ("qid", "docno", "query_vec", "doc_vec")
        missing = [column for column in required if column not in inp]
        if missing:
            raise ValueError(f"Missing PyTerrier candidate columns: {', '.join(missing)}.")
        if not inp.columns.is_unique:
            raise ValueError("PyTerrier candidate column names must be unique.")
        if inp[["qid", "docno"]].isna().any().any():
            raise ValueError("qid and docno must not contain missing values.")
        if inp.duplicated(subset=["qid", "docno"]).any():
            raise ValueError("Candidate docno values must be unique within each qid.")

        if inp.empty:
            output = inp.copy()
            if "score" in output and "upstream_score" not in output:
                output["upstream_score"] = output["score"].copy()
            output["score"] = pd.Series(dtype="float64")
            output["base_score"] = pd.Series(dtype="float64")
            return pt.model.add_ranks(output)

        groups = []
        for qid, group in inp.groupby("qid", sort=False, observed=True):
            queries = [_vector(value, "query_vec") for value in group["query_vec"]]
            query = queries[0]
            if any(not np.array_equal(query, value) for value in queries[1:]):
                raise ValueError(f"query_vec must be identical within qid {qid!r}.")
            docs = [_vector(value, "doc_vec") for value in group["doc_vec"]]
            if any(doc.shape != query.shape for doc in docs):
                raise ValueError(f"query_vec and doc_vec dimensions must match for qid {qid!r}.")

            results = self.adapter.rank_embeddings(query, np.stack(docs))
            output = group.iloc[[result.index for result in results]].copy()
            if "score" in output and "upstream_score" not in output:
                output["upstream_score"] = output["score"].copy()
            output["score"] = [result.adapted_score for result in results]
            output["base_score"] = [result.base_score for result in results]
            groups.append(output)

        return pt.model.add_ranks(pd.concat(groups, ignore_index=True))
