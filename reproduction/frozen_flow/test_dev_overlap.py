import itertools
import unittest

from frozen_flow.dev_overlap import hit_words, length_shuffle_mean


class DevOverlapTest(unittest.TestCase):
    def test_mean_matches_exact_permutations_with_abstention_and_aliases(self):
        gold = {"ab": {"a", "alias"}, "bc": {"b"}, "cd": {"c"}, "long": {"d"}, "zz": {"z"}}
        guesses = {"ab": ["alias", "b"], "bc": ["b"], "cd": [], "long": ["d"], "zz": []}
        group = ("ab", "bc", "cd")
        eligible = (*group, "long")
        for k in (1, 2):
            observations = []
            for permutation in itertools.permutations(group):
                shuffled = dict(gold)
                shuffled.update({word: gold[other] for word, other in zip(group, permutation)})
                observations.append(len(hit_words(guesses, shuffled, k)))
            self.assertAlmostEqual(length_shuffle_mean(guesses, gold, eligible, k),
                                   sum(observations) / len(observations))

    def test_only_first_spelling_counts_as_global_top1(self):
        guesses = {"x": ["wrong", "right"], "y": [], "z": ["ok"]}
        gold = {"x": {"right"}, "y": {"unknown"}, "z": {"ok", "alias"}}
        self.assertEqual(hit_words(guesses, gold, 1), {"z"})
        self.assertEqual(hit_words(guesses, gold, 10), {"x", "z"})
