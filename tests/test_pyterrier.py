import numpy as np
import pytest
import torch
from conftest import make_adapter

pytest.importorskip("pyterrier")

import pandas as pd

from imrnns.pyterrier import IMRNNTransformer


def candidate_frame():
    q1, q2, d1, d2 = np.eye(4, 8, dtype=np.float32)
    return pd.DataFrame(
        {
            "qid": ["q2", "q1", "q2", "q1"],
            "docno": ["a", "b", "b", "a"],
            "query_vec": [q2, q1.tolist(), torch.tensor(q2), q1],
            "doc_vec": [d1, d2, d2, d1.tolist()],
            "score": [0.2, 0.3, 0.1, 0.7],
            "rank": [0, 1, 1, 0],
            "text": ["aaa", "bbb", "bbb", "aaa"],
        },
        index=[7, 8, 7, 9],
    )


def test_transform_matches_adapter_for_each_query_without_encoding():
    adapter, encoder = make_adapter()
    original = candidate_frame()
    stage = IMRNNTransformer(adapter)
    changed = stage.transform(original)

    assert encoder.calls == 0
    assert list(changed["qid"]) == ["q2", "q2", "q1", "q1"]
    for qid, group in original.groupby("qid", sort=False):
        expected = adapter.rank_embeddings(
            np.asarray(group["query_vec"].iloc[0]),
            np.stack(group["doc_vec"].to_list()),
            document_ids=group["docno"].to_list(),
        )
        actual = changed[changed["qid"] == qid]
        assert actual["docno"].to_list() == [item.document_id for item in expected]
        assert actual["rank"].to_list() == [0, 1]
        assert actual["score"].to_list() == pytest.approx([item.adapted_score for item in expected])
        assert actual["base_score"].to_list() == pytest.approx([item.base_score for item in expected])
        assert actual["upstream_score"].to_list() == [
            group.iloc[item.index]["score"] for item in expected
        ]
        assert actual["text"].to_list() == [group.iloc[item.index]["text"] for item in expected]

    assert original["score"].to_list() == [0.2, 0.3, 0.1, 0.7]
    assert "upstream_score" not in original
    second = stage.transform(changed)
    assert second["upstream_score"].to_list() == changed["upstream_score"].to_list()


def test_transform_is_composable_and_has_empty_result_schema():
    adapter, _ = make_adapter()
    stage = IMRNNTransformer(adapter)
    pipeline = stage % 1
    frame = candidate_frame()
    output = pipeline.transform(frame)
    assert output["rank"].to_list() == [0, 0]

    empty = stage.transform(frame.iloc[:0])
    assert empty.empty
    assert {"qid", "docno", "score", "rank", "base_score", "upstream_score"} <= set(empty)


@pytest.mark.parametrize(
    ("alter", "error"),
    [
        (lambda frame: frame.drop(columns="doc_vec"), "Missing.*doc_vec"),
        (lambda frame: frame.assign(docno=["a", "b", "a", "a"]), "unique within each qid"),
        (lambda frame: frame.assign(qid=["q2", None, "q2", "q1"]), "missing values"),
        (lambda frame: frame.assign(query_vec=[np.zeros(8)] * 3 + [np.ones(8)]), "identical within qid"),
        (lambda frame: frame.assign(doc_vec=[np.full(8, np.nan)] * 4), "finite"),
        (lambda frame: frame.assign(doc_vec=[np.full(7, 1.0)] * 4), "dimensions must match"),
        (
            lambda frame: frame.assign(query_vec=[np.ones(7)] * 4, doc_vec=[np.ones(7)] * 4),
            "expects 8-dimensional embeddings",
        ),
    ],
)
def test_transform_rejects_invalid_candidate_frames(alter, error):
    adapter, _ = make_adapter()
    with pytest.raises(ValueError, match=error):
        IMRNNTransformer(adapter).transform(alter(candidate_frame()))
