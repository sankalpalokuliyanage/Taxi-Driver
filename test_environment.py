import unittest

from environment import TaxiDriverEnvironment


class TaxiTests(unittest.TestCase):
    def setUp(self):
        self.env = TaxiDriverEnvironment()

    def test_all_state_ids(self):
        e = self.env
        for state in range(500):
            self.assertEqual(e.encode(*e.decode(state)), state)
        self.assertEqual(e.encode(2, 2, e.RED, e.GREEN), 241)

    def test_reset(self):
        e = self.env
        for seed in range(100):
            state = e.reset(seed)
            self.assertEqual(e.reset(seed), state)
            _, _, p, d = e.decode(state)
            self.assertLess(p, 4)
            self.assertNotEqual(p, d)

    def test_walls_and_edges(self):
        e = self.env
        for row, col in e.WALLS:
            for c, action in [(col, e.EAST), (col + 1, e.WEST)]:
                e.state = e.encode(row, c, 0, 1)
                before = e.state
                self.assertEqual(e.step(action), (before, -1, False))
        for state, actions in [(1, (e.NORTH, e.WEST)), (481, (e.SOUTH, e.EAST))]:
            e.state = state
            for action in actions:
                self.assertEqual(e.step(action), (state, -1, False))

    def test_delivery(self):
        e = self.env
        e.state = e.encode(2, 2, e.RED, e.GREEN)
        score = 0
        for action in [e.WEST]*2 + [e.NORTH]*2 + [e.PICKUP] + [e.SOUTH]*2 + [e.EAST]*4 + [e.NORTH]*2:
            _, reward, done = e.step(action)
            self.assertFalse(done)
            score += reward
        _, reward, done = e.step(e.DROPOFF)
        self.assertEqual((reward, done, score + reward), (20, True, 7))
        with self.assertRaises(RuntimeError):
            e.step(e.SOUTH)
        e.reset()
        self.assertFalse(e.done)

    def test_illegal_actions_and_transfer(self):
        e = self.env
        e.state = 241
        for action in (e.PICKUP, e.DROPOFF):
            self.assertEqual(e.step(action), (241, -10, False))
        e.state = e.encode(2, 2, e.IN_TAXI, e.GREEN)
        for action in (e.PICKUP, e.DROPOFF):
            self.assertEqual(e.step(action), (257, -10, False))
        e.state = e.encode(4, 0, e.IN_TAXI, e.GREEN)
        self.assertEqual(e.step(e.DROPOFF), (409, -1, False))
        self.assertEqual(e.step(e.PICKUP), (417, -1, False))

    def test_invalid_input(self):
        for action in (True, 1.5):
            with self.assertRaises(TypeError):
                self.env.step(action)
        for action in (-1, 6):
            with self.assertRaises(ValueError):
                self.env.step(action)


if __name__ == "__main__":
    unittest.main()
