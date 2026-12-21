"""Run bounded trips and compare policies on every possible starting trip."""
from dataclasses import dataclass
from statistics import mean

from environment import TaxiDriverEnvironment as Taxi


@dataclass(frozen=True)
class Trip:
    score: int
    steps: int
    illegal_pickups: int
    illegal_dropoffs: int
    delivered: bool


def run_trip(env, agent, *, learn=False, limit=200):
    if limit < 1 or env.done:
        raise ValueError("Start an unfinished trip with a positive step limit.")
    score = pickups = dropoffs = 0
    state = env.state
    action = agent.choose_action(state, explore=learn)
    for step in range(1, limit + 1):
        new, reward, done = env.step(action)
        score += reward
        if reward == -10:
            pickups += action == Taxi.PICKUP
            dropoffs += action == Taxi.DROPOFF
        # Sample once: SARSA learns from the action we will actually take.
        following = None if done else agent.choose_action(new, explore=learn)
        if learn:
            agent.update(state, action, reward, new, done, following)
        if done:
            break
        state, action = new, following
    return Trip(score, step, pickups, dropoffs, done)


def train(agent, episodes=5000, seed=42, decay=0.999, floor=0.01):
    if episodes < 1 or not 0 < decay <= 1 or not 0 <= floor <= 1:
        raise ValueError("Check episodes, epsilon decay and floor.")
    env = Taxi(seed)
    history = []
    minimum = min(floor, agent.epsilon)
    for _ in range(episodes):
        env.reset()
        history.append(run_trip(env, agent, learn=True))
        agent.epsilon = max(minimum, agent.epsilon * decay)
    return history


def evaluate(agent):
    env = Taxi()
    trips = []
    for state in range(Taxi.num_states):
        _, _, passenger, goal = env.decode(state)
        if passenger != Taxi.IN_TAXI and passenger != goal:
            env.state = state
            trips.append(run_trip(env, agent))
    return trips


def summary(trips):
    return dict(deliveries=sum(t.delivered for t in trips),
                trips=len(trips),
                mean_return=round(mean(t.score for t in trips), 3),
                mean_steps=round(mean(t.steps for t in trips), 3),
                illegal_pickups=sum(t.illegal_pickups for t in trips),
                illegal_dropoffs=sum(t.illegal_dropoffs for t in trips))
