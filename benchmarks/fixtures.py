"""Rebuild the two deterministic feature-only CSVs and provide external benchmark labels."""
import csv
import random
from pathlib import Path


def rows(mixed):
    rng = random.Random(205)
    for i in range(300):
        group = i % 3
        rare = i % 20 == 0
        level = (15, 45, 75)[group] + rng.gauss(0, 4)
        load = 0.7 * level + rng.gauss(0, 5)
        heat = (50, 22, 60)[group] + rng.gauss(0, 5)
        noise = rng.gauss(0, 1.5)
        if rare:
            noise += 7 if i % 40 else -7
            heat += 18
        record = dict(level=round(level, 3), load=round(load, 3),
                      heat=round(heat, 3), vibration=round(noise, 3))
        if mixed:
            record["mode"] = None if i % 17 == 0 else ("idle", "eco", "burst")[group]
            if i % 13 == 0:
                record["load"] = None
        yield record, group, rare


if __name__ == "__main__":
    for name in ("sensors", "sensors-mixed"):
        data = [r for r, _, _ in rows(name.endswith("mixed"))]
        path = Path(__file__).resolve().parents[1] / "examples" / (name + ".csv")
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
