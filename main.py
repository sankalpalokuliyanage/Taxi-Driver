"""Build the reproducible comparison tables."""
import csv
from pathlib import Path

from agents import RandomAgent, QLearningAgent, SARSAAgent
from training import evaluate, summary, train

RESULTS = Path(__file__).parent / "results"


def save(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    blocks = []
    scores = []
    for label, kind in [("Random", RandomAgent), ("Q-Learning", QLearningAgent),
                        ("SARSA", SARSAAgent)]:
        agent = kind(seed=7)
        if kind is not RandomAgent:
            history = train(agent)
            for end in range(100, len(history) + 1, 100):
                blocks.append(dict(agent=label, episode=end,
                                   **summary(history[end-100:end])))
        scores.append(dict(agent=label, **summary(evaluate(agent))))
        print(scores[-1])
    save("evaluation.csv", scores)
    save("training.csv", blocks)


if __name__ == "__main__":
    main()
