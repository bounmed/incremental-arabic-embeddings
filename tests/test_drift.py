# -*- coding: utf-8 -*-
import unittest

import numpy as np

from arabemb.drift import neighbours, procrustes_align


class TestDrift(unittest.TestCase):
    def test_procrustes_recovers_rotation(self):
        rng = np.random.default_rng(0)
        target = rng.normal(size=(60, 8))
        q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        source = target @ q.T
        recovered = procrustes_align(source, target)
        np.testing.assert_allclose(source @ recovered, target, atol=1e-8)

    def test_neighbours_excludes_self_and_is_rotation_invariant(self):
        rng = np.random.default_rng(1)
        matrix = rng.normal(size=(40, 6))
        nn = neighbours(matrix, k=3)
        for i, row in enumerate(nn):
            self.assertNotIn(i, row)
        q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        rotated = neighbours(matrix @ q, k=3)
        for a, b in zip(nn, rotated):
            self.assertEqual(set(a), set(b))


if __name__ == "__main__":
    unittest.main()
