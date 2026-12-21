"""A 5 x 5 taxi world. Run this file to drive the taxi yourself."""

from numbers import Integral
from random import Random


def _index(value, size, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    if not 0 <= value < size:
        raise ValueError(f"{name} must be between 0 and {size - 1}.")
    return int(value)


class TaxiDriverEnvironment:
    ROWS = COLS = 5
    RED, GREEN, YELLOW, BLUE, IN_TAXI = range(5)
    LOCATIONS = ((0, 0), (0, 4), (4, 0), (4, 3))
    LABELS = "RGYB"
    # Each pair identifies the cell immediately left of a wall.
    WALLS = frozenset({(0, 1), (1, 1), (3, 0), (4, 0), (3, 2), (4, 2)})
    SOUTH, NORTH, EAST, WEST, PICKUP, DROPOFF = range(6)
    MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1))
    num_states = ROWS * COLS * 5 * 4
    num_actions = 6

    def __init__(self, seed=None):
        self.rng = Random(seed)
        self.reset()

    @staticmethod
    def encode(row, col, passenger, destination) -> int:
        """Pack the four observations into one Q-table row number."""
        row = _index(row, 5, "Row")
        col = _index(col, 5, "Column")
        passenger = _index(passenger, 5, "Passenger")
        destination = _index(destination, 4, "Destination")
        return ((row * 5 + col) * 5 + passenger) * 4 + destination

    @classmethod
    def decode(cls, state) -> tuple[int, int, int, int]:
        state = _index(state, cls.num_states, "State")
        state, destination = divmod(state, 4)
        position, passenger = divmod(state, 5)
        row, col = divmod(position, 5)
        return row, col, passenger, destination

    def reset(self, seed=None) -> int:
        """Choose a taxi position and two distinct landmarks."""
        if seed is not None:
            self.rng.seed(seed)
        passenger, destination = self.rng.sample(range(4), 2)
        self.state = self.encode(self.rng.randrange(5), self.rng.randrange(5),
                                 passenger, destination)
        return self.state

    @property
    def done(self) -> bool:
        _, _, passenger, destination = self.decode(self.state)
        return passenger == destination

    def step(self, action: int) -> tuple[int, int, bool]:
        """Return (next_state, reward, done). Only delivery ends the trip."""
        if self.done:
            raise RuntimeError("Passenger delivered. Call reset() for another trip.")
        action = _index(action, self.num_actions, "Action")
        row, col, passenger, destination = self.decode(self.state)
        here = (row, col)
        reward = -1

        if action < self.PICKUP:
            dr, dc = self.MOVES[action]
            nr, nc = row + dr, col + dc
            blocked = dc != 0 and (row, min(col, nc)) in self.WALLS
            if not blocked and 0 <= nr < self.ROWS and 0 <= nc < self.COLS:
                row, col = nr, nc
        elif action == self.PICKUP:
            if passenger != self.IN_TAXI and here == self.LOCATIONS[passenger]:
                passenger = self.IN_TAXI
            else:
                reward = -10
        elif passenger != self.IN_TAXI or here not in self.LOCATIONS:
            reward = -10
        else:
            # At another landmark the passenger waits there for a new pickup.
            passenger = self.LOCATIONS.index(here)
            if passenger == destination:
                reward = 20

        self.state = self.encode(row, col, passenger, destination)
        return self.state, reward, self.done

    def render(self) -> str:
        row, col, passenger, destination = self.decode(self.state)
        tiles = dict(zip(self.LOCATIONS, self.LABELS))
        lines = ["+--------------+"]
        for r in range(self.ROWS):
            line = "|"
            for c in range(self.COLS):
                line += "T" if (r, c) == (row, col) else " "
                line += tiles.get((r, c), ".")
                line += "|" if c == 4 or (r, c) in self.WALLS else " "
            lines.append(line)
        lines.append("+--------------+")
        location = "in taxi" if passenger == self.IN_TAXI else self.LABELS[passenger]
        lines.append(f"Passenger: {location} | Destination: {self.LABELS[destination]}")
        return "\n".join(lines)


def play():
    env = TaxiDriverEnvironment()
    keys = {"w": env.NORTH, "a": env.WEST, "s": env.SOUTH, "d": env.EAST,
            "p": env.PICKUP, "o": env.DROPOFF}
    score = 0
    print("T = taxi, | = wall, R/G/Y/B = landmarks")
    while True:
        print(env.render())
        try:
            key = input("WASD move, P pickup, O drop off, R reset, Q quit: ").strip().lower()
        except EOFError:
            break
        if key == "q":
            break
        if key == "r":
            env.reset()
            score = 0
        elif env.done:
            print("Press R for a new trip.")
        elif key in keys:
            state, reward, done = env.step(keys[key])
            score += reward
            print(f"State {state} | Reward {reward} | Score {score}")
            if done:
                print("Passenger delivered!")
            elif reward == -10:
                print("Illegal pickup or drop-off.")
        else:
            print("Unknown key.")


if __name__ == "__main__":
    play()
