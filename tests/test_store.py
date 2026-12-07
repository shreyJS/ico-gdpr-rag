import numpy as np
import pytest

from app.store import IndexMismatchError, InMemoryStore
from tests.conftest import CHUNKS, FakeEmbedder


def test_search_returns_most_similar_first(store):
    q = FakeEmbedder().embed_query("how long can we keep personal data retention")
    top = store.search(q, 2)
    assert top[0][0].id == "a-000"
    assert top[0][1] >= top[1][1]


def test_save_load_roundtrip(tmp_path, store):
    store.meta = {"embed_model": "m", "dims": 128}
    store.save(tmp_path)
    loaded = InMemoryStore.load(tmp_path, expect_model="m", expect_dims=128)
    assert [c.id for c in loaded.chunks] == [c.id for c in CHUNKS]
    assert np.allclose(loaded.vectors, store.vectors)


def test_load_refuses_mismatched_embedding_model(tmp_path, store):
    store.meta = {"embed_model": "m", "dims": 128}
    store.save(tmp_path)
    with pytest.raises(IndexMismatchError):
        InMemoryStore.load(tmp_path, expect_model="other", expect_dims=128)
