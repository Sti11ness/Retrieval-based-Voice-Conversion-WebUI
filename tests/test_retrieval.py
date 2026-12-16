import os
import tempfile
import unittest

import faiss
import numpy as np

from infer.vc.retrieval import load_index, retrieve


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.vectors = self.rng.standard_normal((512, 16)).astype("float32")
        self.query = self.rng.standard_normal((20, 16)).astype("float32")
        threads = faiss.omp_get_max_threads()
        self.addCleanup(faiss.omp_set_num_threads, threads)
        faiss.omp_set_num_threads(1)

    def load(self, index):
        with tempfile.TemporaryDirectory() as folder:
            filename = os.path.join(folder, "test.index")
            faiss.write_index(index, filename)
            return load_index(filename)

    def test_matches_full_reconstruction(self):
        for factory in ("IVF8,Flat", "Flat"):
            with self.subTest(factory=factory):
                index = faiss.index_factory(16, factory)
                index.train(self.vectors)
                index.add(self.vectors)
                index, vectors = self.load(index)
                self.assertEqual(vectors is None, factory == "IVF8,Flat")

                scores, ids = index.search(self.query, 8)
                self.assertTrue((ids >= 0).all())
                weights = np.square(1 / scores)
                weights /= weights.sum(axis=1, keepdims=True)
                full = index.reconstruct_n(0, index.ntotal)
                expected = np.sum(full[ids] * weights[:, :, None], axis=1)
                np.testing.assert_array_equal(
                    retrieve(index, vectors, self.query), expected
                )

    def test_incomplete_lists_and_exact_matches(self):
        index = faiss.index_factory(16, "IVF8,Flat")
        index.train(self.vectors)
        index.add(self.vectors[:1])
        index, vectors = self.load(index)
        query = self.vectors[:50]
        _, ids = index.search(query, 8)
        empty = ids[:, 0] == -1
        self.assertTrue(empty.any())
        self.assertFalse(empty[0])
        result = retrieve(index, vectors, query)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(result[empty], query[empty])
        np.testing.assert_array_equal(result[0], query[0])

    def test_empty_index_keeps_input(self):
        index, vectors = self.load(faiss.IndexFlatL2(16))
        np.testing.assert_array_equal(retrieve(index, vectors, self.query), self.query)


if __name__ == "__main__":
    unittest.main()
