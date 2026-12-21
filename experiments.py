"""Compare fixed and decaying exploration with matched seeds."""
from agents import QLearningAgent, SARSAAgent
from main import save
from training import evaluate, summary, train


def main():
    rows = []
    for kind in (QLearningAgent, SARSAAgent):
        for initial, decay in [(0.0, 1), (0.1, 1), (0.3, 1), (0.3, 0.997)]:
            for seed in (7, 8, 9):
                agent = kind(epsilon=initial, seed=seed)
                history = train(agent, 1500, seed=seed + 35, decay=decay)
                stats = summary(history)
                rows.append(dict(agent=kind.__name__, seed=seed, epsilon=initial,
                                 decay=decay, training_return=stats["mean_return"],
                                 training_illegal=stats["illegal_pickups"] + stats["illegal_dropoffs"],
                                 **summary(evaluate(agent))))
            print(kind.__name__, initial, decay, [r["deliveries"] for r in rows[-3:]])
    save("exploration.csv", rows)


if __name__ == "__main__":
    main()
