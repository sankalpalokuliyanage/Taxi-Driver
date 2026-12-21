import unittest

from agents import RandomAgent


class AgentTests(unittest.TestCase):
    def test_uniform_action_range_and_replay(self):
        a, b = RandomAgent(7), RandomAgent(7)
        actions = [a.choose_action(241) for _ in range(100)]
        self.assertEqual(set(actions), set(range(6)))
        self.assertEqual(actions, [b.choose_action(0) for _ in actions])

    def test_q_learning(self):
        from agents import QLearningAgent
        a = QLearningAgent(alpha=0.5, gamma=0.9)
        a.q[2][3] = 10
        a.update(1, 0, -1, 2, False, 1)
        self.assertEqual(a.q[1][0], 4)
        a.update(1, 0, 20, 2, True)
        self.assertEqual(a.q[1][0], 12)
        self.assertEqual(a.choose_action(2, explore=False), 3)

    def test_sarsa_uses_selected_action(self):
        from agents import SARSAAgent
        a = SARSAAgent(alpha=1, gamma=0.5)
        a.q[2][:2] = [12, -4]
        a.update(1, 0, -1, 2, False, 1)
        self.assertEqual(a.q[1][0], -3)
        a.update(1, 0, 20, 2, True)
        self.assertEqual(a.q[1][0], 20)
        with self.assertRaises(ValueError):
            a.update(1, 0, -1, 2, False)
