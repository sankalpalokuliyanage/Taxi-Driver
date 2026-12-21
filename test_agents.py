import unittest

from agents import RandomAgent


class AgentTests(unittest.TestCase):
    def test_uniform_action_range_and_replay(self):
        a, b = RandomAgent(7), RandomAgent(7)
        actions = [a.choose_action(241) for _ in range(100)]
        self.assertEqual(set(actions), set(range(6)))
        self.assertEqual(actions, [b.choose_action(0) for _ in actions])
