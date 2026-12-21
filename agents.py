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


class TabularAgent:
    def __init__(self, alpha=0.5, gamma=0.95, epsilon=0.1, seed=None):
        if not (0 < alpha <= 1 and 0 <= gamma <= 1 and 0 <= epsilon <= 1):
            raise ValueError("Use 0 < alpha <= 1 and gamma, epsilon in [0, 1].")
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.rng = Random(seed)
        self.q = [[0.0] * Taxi.num_actions for _ in range(Taxi.num_states)]

    def choose_action(self, state, *, explore=True):
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(Taxi.num_actions)
        values = self.q[state]
        best = max(values)
        return self.rng.choice([i for i, value in enumerate(values) if value == best])

    def update(self, state, action, reward, next_state, done, next_action=None):
        target = reward
        if not done:
            target += self.gamma * self.future_value(next_state, next_action)
        self.q[state][action] += self.alpha * (target - self.q[state][action])

    def future_value(self, next_state, next_action):
        raise NotImplementedError


class QLearningAgent(TabularAgent):
    def future_value(self, next_state, next_action=None):
        return max(self.q[next_state])


class SARSAAgent(TabularAgent):
    def future_value(self, next_state, next_action):
        if next_action is None:
            raise ValueError("SARSA needs the next action on nonterminal moves.")
        return self.q[next_state][next_action]
