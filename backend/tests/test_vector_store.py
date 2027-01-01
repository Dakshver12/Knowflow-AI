"""Tests for VectorStore persistence, empty-delete cleanup, and mismatch safety."""

from __future__ import annotations

import pickle
import sys
import types

import numpy as np

from app.core.settings import settings
from app.retrieval.vector_store import VectorStore


class _FakeIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self._vecs: list[np.ndarray] = []

    @property
    def ntotal(self) -> int:
        return len(self._vecs)

    def add(self, vecs: np.ndarray) -> None:
        for row in vecs:
            self._vecs.append(np.asarray(row, dtype=np.float32))

    def reconstruct(self, fid: int) -> np.ndarray:
        return self._vecs[fid]


def _install_fake_faiss(monkeypatch):
    fake = types.ModuleType("faiss")
    fake.METRIC_INNER_PRODUCT = 0
    fake.IndexFlatIP = _FakeIndex
    fake.IndexHNSWFlat = lambda dim, _m, _metric: _FakeIndex(dim)

    def write_index(idx: _FakeIndex, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(idx, f)

    def read_index(path: str) -> _FakeIndex:
        with open(path, "rb") as f:
            return pickle.load(f)

    fake.write_index = write_index
    fake.read_index = read_index
    monkeypatch.setitem(sys.modules, "faiss", fake)
    return fake


def test_deleting_last_vector_removes_index_file(tmp_path, monkeypatch):
    _install_fake_faiss(monkeypatch)
    monkeypatch.setattr(settings, "index_dir", tmp_path)
    monkeypatch.setattr(settings, "faiss_index_type", "flat")

    store = VectorStore()
    vecs = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    store.add(vecs, [101])
    assert (tmp_path / "faiss.index").exists()

    store.remove_by_chunk_db_ids({101})
    assert not (tmp_path / "faiss.index").exists()

    reloaded = VectorStore()
    assert reloaded.total_vectors() == 0


def test_mismatched_index_and_id_map_resets_cleanly(tmp_path, monkeypatch):
    fake_faiss = _install_fake_faiss(monkeypatch)
    monkeypatch.setattr(settings, "index_dir", tmp_path)

    index = fake_faiss.IndexFlatIP(4)
    index.add(np.ones((2, 4), dtype=np.float32))
    fake_faiss.write_index(index, str(tmp_path / "faiss.index"))
    with open(tmp_path / "faiss_id_map.pkl", "wb") as f:
        pickle.dump([1], f)  # intentionally mismatched (1 ID vs 2 vectors)

    store = VectorStore()
    assert store.total_vectors() == 0


def test_remove_loads_index_from_disk_before_checking_id_map(tmp_path, monkeypatch):
    _install_fake_faiss(monkeypatch)
    monkeypatch.setattr(settings, "index_dir", tmp_path)
    monkeypatch.setattr(settings, "faiss_index_type", "flat")

    first = VectorStore()
    first.add(np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32), [10, 20])

    # Fresh instance has empty _id_map until loaded from disk.
    cold = VectorStore()
    cold.remove_by_chunk_db_ids({10})

    reloaded = VectorStore()
    assert reloaded.total_vectors() == 1
