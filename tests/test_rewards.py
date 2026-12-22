import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "clip_pilot"))

import rewards  # noqa: E402


class Rewards(unittest.TestCase):
    def test_answer_after_marker(self):
        self.assertEqual(rewards.extract_answer("3 apples and 4 pears\n#### 7"), 7.0)
        self.assertEqual(rewards.extract_answer("so the total is $1,250.50.\n#### 1,250.50"), 1250.5)

    def test_answer_without_marker_is_last_number(self):
        self.assertEqual(rewards.extract_answer("first 12, then 30 in total."), 30.0)
        self.assertIsNone(rewards.extract_answer("no digits here"))

    def test_marker_without_number_falls_back(self):
        self.assertEqual(rewards.extract_answer("we get 5\n#### five"), 5.0)

    def test_gold_and_correctness(self):
        gold = rewards.gold_answer("He has 2+3=<<2+3=5>>5\n#### 5")
        self.assertEqual(gold, 5.0)
        self.assertEqual(rewards.correctness("...\n#### 5.0", gold), 1.0)
        self.assertEqual(rewards.correctness("...\n#### -5", gold), 0.0)
        self.assertEqual(rewards.correctness("nothing", gold), 0.0)

    def test_brevity(self):
        self.assertEqual(rewards.brevity(64, 256), 0.75)
        self.assertEqual(rewards.brevity(300, 256), 0.0)
        self.assertEqual(rewards.brevity(1, 256, floor=128), 0.5)
        self.assertEqual(rewards.brevity(128, 256, floor=128), 0.5)
        self.assertEqual(rewards.brevity(192, 256, floor=128), 0.25)

    def test_standardize(self):
        self.assertEqual(rewards.standardize([1.0, 1.0, 1.0]), [0.0, 0.0, 0.0])
        out = rewards.standardize([0.0, 0.0, 1.0, 1.0])
        self.assertEqual(out, [-1.0, -1.0, 1.0, 1.0])

    def test_channel_terms_per_group(self):
        terms = rewards.channel_terms([[0.0, 1.0, 1.0, 1.0], [0.2, 0.4, 0.5, 0.7]], (1.0, 0.5), 2)
        self.assertEqual(terms[0], [-1.0, 1.0, 0.0, 0.0])
        for got, want in zip(terms[1], [-0.5, 0.5, -0.5, 0.5]):
            self.assertAlmostEqual(got, want)

    def test_sign_conflict(self):
        self.assertTrue(rewards.sign_conflict((1.0, -0.5)))
        self.assertFalse(rewards.sign_conflict((1.0, 0.0)))
        self.assertFalse(rewards.sign_conflict((-1.0, -0.5)))


if __name__ == "__main__":
    unittest.main()
