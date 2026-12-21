"""Watch trained drivers or take the wheel. Requires Python with Tk."""
import tkinter as tk
from tkinter import ttk

from agents import RandomAgent, QLearningAgent, SARSAAgent
from environment import TaxiDriverEnvironment as Taxi
from training import train

NAMES = ("South", "North", "East", "West", "Pickup", "Drop off")
COLORS = ("#ff8577", "#63e3b3", "#ffd65e", "#87c6ff")


def drivers():
    agents = {"Manual": None, "Random": RandomAgent(7),
              "Q-Learning": QLearningAgent(seed=7), "SARSA": SARSAAgent(seed=7)}
    for name in ("Q-Learning", "SARSA"):
        train(agents[name])
    return agents


class Simulator:
    def __init__(self, root, agents):
        self.root, self.agents = root, agents
        self.env = Taxi()
        self.start = self.env.encode(2, 2, Taxi.RED, Taxi.GREEN)
        self.timer = None
        root.title("Taxi Driver")
        root.configure(bg="#102038")
        self.mode = tk.StringVar(root, "Q-Learning")
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        menu = ttk.Combobox(bar, textvariable=self.mode, values=list(agents),
                            state="readonly", width=12)
        menu.pack(side="left")
        menu.bind("<<ComboboxSelected>>", lambda _: self.reset())
        for name, fn in [("New trip", self.new), ("Replay", self.reset),
                         ("Step", self.step), ("Run / Pause", self.toggle)]:
            ttk.Button(bar, text=name, command=fn).pack(side="left", padx=2)
        self.canvas = tk.Canvas(root, width=520, height=490, bg="#102038", highlightthickness=0)
        self.canvas.pack()
        panel = ttk.Frame(root, padding=6)
        panel.pack(fill="x")
        self.buttons = []
        for i, name in enumerate(NAMES):
            button = ttk.Button(panel, text=name, width=9, command=lambda a=i: self.step(a))
            button.pack(side="left", expand=True)
            self.buttons.append(button)
        self.reset()

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def reset(self):
        self.pause()
        self.env.state = self.start
        self.steps = self.score = self.illegal = 0
        for button in self.buttons:
            button.configure(state="normal" if self.mode.get() == "Manual" else "disabled")
        self.draw("Use the six buttons" if self.mode.get() == "Manual" else "Choose Step or Run")

    def new(self):
        self.start = self.env.reset()
        self.reset()

    def toggle(self):
        if self.timer is not None:
            self.pause()
        elif self.mode.get() != "Manual":
            self.tick()

    def tick(self):
        self.timer = None
        self.step()
        if not self.env.done and self.steps < 200:
            self.timer = self.root.after(260, self.tick)

    def step(self, action=None):
        if self.env.done or self.steps >= 200:
            return
        if action is None:
            agent = self.agents[self.mode.get()]
            if agent is None:
                return
            action = agent.choose_action(self.env.state, explore=False)
        _, reward, done = self.env.step(action)
        self.steps += 1
        self.score += reward
        self.illegal += reward == -10
        message = f"{NAMES[action]}   {reward:+d}"
        if done:
            message += "   Delivered!"
        elif self.steps == 200:
            message += "   Time limit"
        elif reward == -10:
            message += "   Illegal action"
        self.draw(message)

    def draw(self, message):
        c, env = self.canvas, self.env
        c.delete("all")
        row, col, p, d = env.decode(env.state)
        passenger = "On board" if p == Taxi.IN_TAXI else Taxi.LABELS[p]

        def text(x, y, label, color="white", size=12):
            c.create_text(x, y, text=label, fill=color, font=("Segoe UI", size, "bold"))

        text(260, 24, f"Passenger   {passenger}      /      Destination   {Taxi.LABELS[d]}")
        for r in range(5):
            for k in range(5):
                x, y = 80 + k*72, 50 + r*72
                c.create_rectangle(x, y, x+72, y+72, fill="#203753", outline="#435878")
                if (r, k) in Taxi.LOCATIONS:
                    i = Taxi.LOCATIONS.index((r, k))
                    text(x+36, y+15, Taxi.LABELS[i], COLORS[i])
                    if i == d:
                        c.create_rectangle(x+4, y+4, x+68, y+68, outline=COLORS[i], width=3)
                    if i == p and not env.done:
                        c.create_oval(x+12, y+11, x+20, y+19, fill=COLORS[i], outline="")
                if (r, k) == (row, col):
                    for dx in (22, 50):
                        c.create_oval(x+dx-6, y+48, x+dx+6, y+60, fill="#071427")
                    c.create_rectangle(x+21, y+30, x+51, y+43, fill="#ffcb50", outline="")
                    c.create_rectangle(x+12, y+40, x+60, y+53, fill="#ffcb50", outline="")
                    text(x+36, y+45, "TAXI", "#122239", 9)
        for r, k in Taxi.WALLS:
            x, y = 80 + (k+1)*72, 50 + r*72
            c.create_line(x, y, x, y+72, fill="#f5ede0", width=5)
        text(260, 438, message, "#ffcd63")
        text(260, 468, f"Steps {self.steps}/200     Score {self.score}     Illegal {self.illegal}")


if __name__ == "__main__":
    print("Training both drivers before opening the simulator...")
    policies = drivers()
    window = tk.Tk()
    Simulator(window, policies)
    window.mainloop()
