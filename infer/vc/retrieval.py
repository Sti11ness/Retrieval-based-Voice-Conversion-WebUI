"""Nearest-neighbor retrieval for offline voice conversion."""

import faiss
import numpy as np


def load_index(path):
    index = faiss.read_index(path)
    # The trainer writes IVF...,Flat. FAISS can return these vectors directly
    # from the matching inverted lists, without a direct map or a full copy.
    if type(index) is faiss.IndexIVFFlat:
        return index, None
    return index, index.reconstruct_n(0, index.ntotal)


def retrieve(index, index_vectors, query):
    if index.ntotal == 0:
        return query

    if index_vectors is None:
        scores, ids, neighbors = index.search_and_reconstruct(query, 8)
    else:
        scores, ids = index.search(query, k=8)
        neighbors = index_vectors[ids]

    # Short lists have -1 labels and FAISS may fill their vectors with NaNs.
    missing = ids < 0
    neighbors[missing] = 0
    # Bound exact matches before squaring the reciprocal in float32.
    weights = np.square(1 / np.maximum(np.abs(scores), 1e-18))
    weights[missing] = 0
    totals = weights.sum(axis=1, keepdims=True)
    np.divide(weights, totals, out=weights, where=totals > 0)
    result = np.sum(neighbors * weights[:, :, None], axis=1)
    empty = totals[:, 0] == 0
    result[empty] = query[empty]
    return result
