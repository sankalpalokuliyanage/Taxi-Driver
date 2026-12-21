"""Render training and evaluation data as a standalone SVG."""
import csv
from xml.etree import ElementTree as ET

from main import RESULTS


def read(name):
    with (RESULTS / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def draw():
    data = read("training.csv")
    scores = read("evaluation.csv")
    colors = {"Random": "#ff987e", "Q-Learning": "#50e1bd", "SARSA": "#ffcd63"}
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                     viewBox="0 0 960 510", fill="#f4f7fc", **{"font-family": "Arial, sans-serif"})

    def label(x, y, text, color="#eef3fa", size=16):
        ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color,
                      **{"font-size": str(size)}).text = str(text)

    ET.SubElement(svg, "rect", width="960", height="510", rx="22", fill="#102038")
    label(36, 47, "Taxi Driver   /   300 starting trips", size=30)
    for i, s in enumerate(scores):
        x = 36 + i * 303
        name = s["agent"]
        label(x, 93, name, colors[name], 21)
        label(x, 130, s["deliveries"] + " / 300 delivered", size=22)
        label(x, 159, "Mean return   " + s["mean_return"], "#bfd1e2")
    label(36, 211, "Training   /   averages over 100 trips", size=21)
    for left, title, metric in [(88, "Return per trip", "mean_return"),
                                (554, "Illegal actions per trip", "illegal")]:
        label(left, 250, title)
        lines = {}
        for name in ("Q-Learning", "SARSA"):
            lines[name] = [float(r[metric]) if metric != "illegal" else
                           (int(r["illegal_pickups"]) + int(r["illegal_dropoffs"])) / int(r["trips"])
                           for r in data if r["agent"] == name]
        low = min(0, min(map(min, lines.values())))
        high = max(1, max(map(max, lines.values())))
        for k in range(5):
            y = 280 + k * 39
            label(left - 56, y + 5, f"{high - (high-low)*k/4:.1f}", "#bfd1e2", 13)
            ET.SubElement(svg, "path", d=f"M{left} {y}h360", stroke="#354962")
        for name, values in lines.items():
            points = " ".join(f"{left+360*i/(len(values)-1):.2f},{280+156*(high-v)/(high-low):.2f}"
                              for i, v in enumerate(values))
            ET.SubElement(svg, "polyline", points=points, fill="none", stroke=colors[name],
                          **{"stroke-width": "3", "stroke-dasharray": "6 3" if name == "SARSA" else "none"})
        label(left, 469, "100", size=14)
        label(left + 145, 469, "Episode", size=14)
        label(left + 320, 469, "5,000", size=14)
    ET.ElementTree(svg).write(RESULTS / "comparison.svg", encoding="utf-8")


if __name__ == "__main__":
    draw()
