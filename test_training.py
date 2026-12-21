import unittest

from agents import QLearningAgent, SARSAAgent
from environment import TaxiDriverEnvironment
from training import evaluate, run_trip, train


class TrainingTests(unittest.TestCase):
    def test_timeout_and_penalties(self):
        a = QLearningAgent()
        a.q[241][4] = 10
        env = TaxiDriverEnvironment()
        env.state = 241
        result = run_trip(env, a, limit=3)
        self.assertEqual((result.score, result.illegal_pickups), (-30, 3))
        self.assertFalse(result.delivered)
        self.assertEqual(a.q[241][4], 10)

    def test_training_replay(self):
        for kind in (QLearningAgent, SARSAAgent):
            a, b = kind(seed=1), kind(seed=1)
            self.assertEqual(train(a, 20, decay=0.5), train(b, 20, decay=0.5))
            self.assertEqual(a.epsilon, 0.01)
            self.assertEqual(a.q, b.q)

    def test_evaluation_is_frozen(self):
        agent = QLearningAgent(seed=3)
        train(agent, 3000)
        before = [row[:] for row in agent.q]
        trips = evaluate(agent)
        self.assertEqual(len(trips), 300)
        self.assertGreater(sum(t.delivered for t in trips), 270)
        self.assertEqual(before, agent.q)
