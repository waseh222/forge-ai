"""Generate three synthetic, feature-free time series with fixed seeds and intervals."""
import math
import random
from datetime import datetime, timedelta
from pathlib import Path


def generate(name):
    rng = random.Random(606)
    start = datetime(2024, 1, 1)
    level = 100
    yield "time,value"
    for t in range(280):
        if name == "weekly":
            stamp = (start + timedelta(days=t)).date().isoformat()
            level = 45 + [4, 9, 13, 6, 12, -8, -14][t % 7]
        elif name == "hourly":
            stamp = (start + timedelta(hours=t)).isoformat() + "Z"
            level = 100 + 0.16*t + 12*math.sin(math.tau*t/24) + rng.gauss(0, 2.5)
        else:
            stamp = (start + timedelta(days=t)).date().isoformat()
            level += rng.gauss(0, 3)
        yield f"{stamp},{level:.6f}"


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "examples"
    for dataset in ["weekly", "hourly", "walk"]:
        (root / (dataset + ".csv")).write_text("\n".join(generate(dataset)) + "\n",
                                              encoding="utf-8", newline="\n")
