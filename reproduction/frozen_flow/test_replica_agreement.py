import unittest

import numpy as np

from frozen_flow.replica_agreement import compare_mode, hard_rounds


class ReplicaAgreementTests(unittest.TestCase):
    def test_recovers_hard_decisions_and_prefix_exactly(self):
        first = np.array([[1., 0], [0, 0]])
        second = np.array([[0., 1], [1, 0]])
        prefix = .9 * np.full((2, 2), .5) + (1-.9) * first
        final = .9 * prefix + (1-.9) * second
        rounds, actual_prefix = hard_rounds(final, [1, 2], 2)
        self.assertEqual(rounds, [{(0, 0)}, {(0, 1), (1, 0)}])
        np.testing.assert_array_equal(prefix, actual_prefix)
        with self.assertRaises(ValueError):
            hard_rounds(final + .001, [1, 2], 2)
        with self.assertRaises(ValueError):
            hard_rounds(final, [2, 2], 2)

    def test_length_conditioned_expectation_excludes_shared_abstentions(self):
        observed = compare_mode({"aa": "X", "bb": "Y", "c": "X"},
                                {"aa": "X", "dd": "Y", "c": "Z"}, {"aa", "bb", "dd", "ee", "c"})
        self.assertEqual(observed, dict(common_sources=2, identical_pairs=1, length_shuffle_expected_pairs=.5))


if __name__ == "__main__":
    unittest.main()
