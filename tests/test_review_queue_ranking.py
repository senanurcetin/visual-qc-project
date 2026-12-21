"""Pins the ranking rule behind the published review-queue figures."""

import importlib.util
import unittest

import numpy as np

HAS_DEPS = all(importlib.util.find_spec(m) for m in ("sklearn", "cv2"))


@unittest.skipUnless(HAS_DEPS, "case-study dependencies not installed")
class ReviewQueueRankingTests(unittest.TestCase):
    def test_queue_ranks_by_top_class_probability_not_entropy(self):
        from analysis.run_neu_case_study import build_review_queue, compute_entropy

        # Row 0 has the lowest top probability, row 1 the highest entropy: the two rules disagree.
        probabilities = np.full((10, 6), 0.002)
        probabilities[:, 0] = 0.99
        probabilities[0] = [0.44, 0.44, 0.03, 0.03, 0.03, 0.03]
        probabilities[1] = [0.45, 0.11, 0.11, 0.11, 0.11, 0.11]
        self.assertEqual(int(np.argmin(probabilities.max(axis=1))), 0)
        self.assertEqual(int(np.argmax(compute_entropy(probabilities))), 1)

        predictions = np.zeros(10, dtype=int)
        targets = np.zeros(10, dtype=int)
        targets[0] = 1  # the only error sits on the least confident row
        ten_percent = build_review_queue(probabilities, predictions, targets)[0]

        self.assertEqual(ten_percent["reviewed_samples"], 1)
        self.assertEqual(ten_percent["captured_errors"], 1)


if __name__ == "__main__":
    unittest.main()
