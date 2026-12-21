"""Policies for the six taxi actions."""
from random import Random

from environment import TaxiDriverEnvironment as Taxi


class RandomAgent:
    """Sample all actions uniformly, even when pickup would be illegal."""

    def __init__(self, seed=None):
        self.rng = Random(seed)

    def choose_action(self, state, *, explore=True):
        return self.rng.randrange(Taxi.num_actions)


if __name__ == "__main__":
    env = Taxi(seed=42)
    driver = RandomAgent(seed=7)
    score = illegal = 0
    for step in range(1, 201):
        action = driver.choose_action(env.state)
        _, reward, done = env.step(action)
        score += reward
        illegal += reward == -10
        if done:
            break
    print(env.render())
    print(f"Steps {step} | Return {score} | Illegal {illegal} | Delivered {done}")
