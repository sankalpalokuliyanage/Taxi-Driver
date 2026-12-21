# 🚕 Taxi Driver

**Can a driver learn when to pick up a passenger just by counting points?**

Drive a taxi across a five-by-five city, then give three agents exactly the same trips. The driver sees its position, where the passenger is and where the passenger wants to go. It has to learn which streets connect and when to open the doors.

![Taxi Driver evaluation and learning curves](results/comparison.svg)

## Take a ride

Use Python 3.10 or newer. The project uses the standard library. The graphical simulator needs Tkinter, which you can check with `python -m tkinter`.

```sh
git clone https://github.com/sankalpalokuliyanage/Taxi-Driver.git
cd Taxi-Driver
python simulator.py
```

Both learning agents train locally before the window appears. The small dot marks the passenger, the outline marks the destination and thick lines are walls.

1. Choose **Manual** and try the first trip. From the center, go west twice, north twice and pick up at Red.
2. The wall blocks a direct trip east. Go south twice, east four times, north twice and drop off at Green. You earn **+7** for 13 ordinary actions and a final +20.
3. Switch to **Random**, **Q-Learning** or **SARSA**. Switching drivers restores the same starting situation. **Step** advances one action and **Run / Pause** controls automatic play.
4. **Replay** restores the starting trip. Random choices can change. **New trip** selects a fresh assignment.

Prefer the terminal? Run `python environment.py` and use WASD, P for pickup, O for drop-off, R to reset and Q to quit. Run `python agents.py` for one random trip.

## What does a state mean?

| Observation | Choices |
| --- | --- |
| Taxi row and column | 5 × 5 positions |
| Passenger | Red, Green, Yellow, Blue or inside the taxi |
| Destination | Red, Green, Yellow or Blue |

The Q-table has **500 rows × 6 actions**. Only 300 rows can start a trip because the passenger starts outside the taxi and the two landmarks must differ. The full state ID lets the driver distinguish waiting for a passenger from carrying one at the same intersection.

```python
from environment import TaxiDriverEnvironment as Taxi

env = Taxi(seed=42)
env.state = Taxi.encode(2, 2, Taxi.RED, Taxi.GREEN)  # 241
state, reward, done = env.step(Taxi.WEST)
print(Taxi.decode(state), reward, done)  # (2, 1, 0, 1) -1 False
```

| Action | Reward | Effect |
| --- | ---: | --- |
| South, north, east or west (0–3) | −1 | Walls and edges keep the taxi in place |
| Pickup (4) at the passenger | −1 | The passenger boards |
| Drop-off (5) at the destination with a passenger | +20 | The trip ends |
| Drop-off with a passenger at another landmark | −1 | The passenger waits there for another pickup |
| Other pickup or drop-off attempts | −10 | The state stays the same |

Training, evaluation and the graphical simulator stop after 200 actions. A timeout counts as an unsuccessful trip. The environment itself ends only on successful delivery.

## How the drivers learn

**Random** samples all six actions equally. The other two drivers start with zeros and use the same update rule.

```python
target = reward if done else reward + gamma * future_value
q[state][action] += alpha * (target - q[state][action])
```

**Q-Learning** uses the best value at the next state. **SARSA** uses the value of the next action the driver actually selected, including exploratory choices. If the best next value is 10 but the driver selects an action worth −4, a reward of −1 and a discount of 0.95 give targets of **8.5** and **−4.8** respectively.

Alpha controls how far the estimate moves toward the target. Gamma discounts later rewards. Epsilon is the probability of trying a uniformly random action. Equal best actions are chosen randomly, so even zero epsilon can produce different paths.

## Reproduce the results

Run these commands from the project folder. Each report replaces its corresponding generated files in [results](results/).

| Command | Output |
| --- | --- |
| `python main.py` | [Evaluation](results/evaluation.csv) and [100-trip training blocks](results/training.csv) |
| `python visualization.py` | [SVG comparison](results/comparison.svg) from those CSVs |
| `python experiments.py` | [Exploration study](results/exploration.csv) with 24 training runs |
| `python -m unittest -v` | Environment, agent and training tests |

### One evaluation across all starting trips

Each learner trained for 5,000 episodes with agent seed 7, environment seed 42, alpha 0.5 and gamma 0.95. Epsilon started at 0.1 and was multiplied by 0.999 after each trip down to 0.01. Evaluation froze the tables and turned off exploration. Random continued sampling. Means include timeouts.

| Driver | Delivered | Mean return | Mean steps | Illegal pickups | Illegal drop-offs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 12/300 | −779.910 | 197.850 | 9,694 | 9,736 |
| Q-Learning | 300/300 | 7.697 | 13.303 | 0 | 0 |
| SARSA | 300/300 | 7.377 | 13.623 | 0 | 0 |

Both trained drivers delivered every passenger in this run. Q-Learning averaged 0.32 fewer actions. This is one seeded comparison in a deterministic city.

### What if the taxi keeps exploring?

The separate study trains for only 1,500 episodes per run. Each cell lists deliveries out of 300 for seeds 7, 8 and 9. Each pair of drivers gets matching starting trips.

| Training epsilon | Q-Learning | SARSA |
| --- | --- | --- |
| Fixed 0 | 297, 297, 296 | 297, 297, 296 |
| Fixed 0.1 | 296, 299, 299 | 233, 205, 208 |
| Fixed 0.3 | 299, 298, 299 | 177, 154, 74 |
| 0.3 × 0.997 each trip, floor 0.01 | 296, 298, 299 | 296, 298, 298 |

With the shorter training budget, reducing exploration helped SARSA in all three trials compared with keeping epsilon at 0.3. Try changing the decay in [experiments.py](experiments.py) and compare training penalties with final delivery counts.

## Read the code

Start with [the city and rewards](environment.py), then [the policies](agents.py) and [the training loop](training.py). The [simulator](simulator.py) uses the same environment. No external RL framework or downloaded model is required.
