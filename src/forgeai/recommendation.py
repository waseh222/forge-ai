"""Implicit positive feedback. Serving and validation use only the standard library."""
import csv
import hashlib
import io
import math
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

FORMAT = "forge-recommend-v7"
TASKS = ("recommendation", "ranking")
MODELS = ("item_cosine", "popularity")
QUALITY = ("precision", "recall", "hit_rate", "ndcg", "baseline_ndcg", "catalog_coverage")
MAX_USERS, MAX_ITEMS, MAX_PAIRS, MAX_HISTORY = 2000, 1000, 12000, 100


def valid_id(value):
    return isinstance(value, str) and 1 <= len(value) <= 128 and value.isprintable() and value == value.strip()


def check_k(k):
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("Use a whole number from 1 to 100 for k.")


def columns(user, item, target, time_column):
    names = [user, item] + [v for v in (target, time_column) if v is not None]
    if not all(map(valid_id, names)) or len(set(names)) != len(names):
        raise ValueError("Use distinct printable user, item, optional weight and time columns.")
    return names


def read(path, byte_limit, user_column, item_column, target, time_column):
    required = columns(user_column, item_column, target, time_column)
    with Path(path).open("rb") as stream:
        raw = stream.read(byte_limit + 1)
    if len(raw) > byte_limit:
        raise ValueError("Interaction CSV exceeds the configured byte limit.")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    if sorted(header) != sorted(required):
        raise ValueError(f"Expected exactly these CSV columns: {required}.")
    events, seen, counts, catalog = [], set(), defaultdict(int), set()
    stamp_format = None
    for row in reader:
        if len(row) != len(header):
            raise ValueError(f"CSV line {reader.line_num}: wrong column count.")
        data = dict(zip(header, row))
        u, i = data[user_column], data[item_column]
        if not valid_id(u) or not valid_id(i):
            raise ValueError(f"CSV line {reader.line_num}: invalid user or item ID.")
        if (u, i) in seen:
            raise ValueError("Duplicate user-item pair. Aggregate each pair before training.")
        seen.add((u, i))
        counts[u] += 1
        catalog.add(i)
        if (len(seen) > MAX_PAIRS or counts[u] > MAX_HISTORY or len(counts) > MAX_USERS
                or len(catalog) > MAX_ITEMS):
            raise ValueError("Limit to 12000 pairs, 2000 users, 1000 items and 100 items per user.")
        weight = float(data[target]) if target else 1.0
        if not 1e-6 <= weight <= 1e6:
            raise ValueError("Use positive weights between 0.000001 and 1000000.")
        stamp = data[time_column] if time_column else ""
        if time_column:
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:T[0-9]{2}:[0-9]{2}:[0-9]{2}Z?)?", stamp):
                raise ValueError("Use ISO dates or timestamps with whole seconds and optional Z.")
            datetime.fromisoformat(stamp)
            if stamp_format is not None and len(stamp) != stamp_format:
                raise ValueError("Use one timestamp format throughout the file.")
            stamp_format = len(stamp)
        events.append((stamp, u, i, weight))
    if len(counts) < 2 or len(catalog) < 2:
        raise ValueError("Need at least two users and two items.")
    return sorted(events), hashlib.sha256(raw).hexdigest()


def histories(events):
    result = {}
    for _, user, item, weight in events:
        result.setdefault(user, {})[item] = weight
    return result


def split(events, chronological, fraction, seed):
    if chronological:
        cutoff = events[-math.ceil(len(events) * fraction)][0]
        train = histories(row for row in events if row[0] < cutoff)
        test = histories(row for row in events if row[0] >= cutoff)
    else:
        rng = random.Random(seed)
        train, test = histories(events), {}
        for user, row in train.items():
            if len(row) > 1:
                size = min(len(row)-1, math.ceil(len(row) * fraction))
                test[user] = {i: row.pop(i) for i in rng.sample(sorted(row), size)}
    if not train or not test:
        raise ValueError("Need both training and holdout interactions. Check timestamps or user histories.")
    return train, test


class Index:
    """Sparse item vectors and a weighted mean of their cosine similarities."""
    def __init__(self, state, estimator):
        self.estimator = estimator
        self.rows = {u: dict(sorted(row.items())) for u, row in sorted(state.items())}
        self.items = defaultdict(dict)
        for u, row in self.rows.items():
            for i, w in row.items():
                self.items[i][u] = w
        self.norms = {i: math.hypot(*v.values()) for i, v in self.items.items()}

    def rank(self, user_id, candidates, k, include_seen=False):
        check_k(k)
        if not valid_id(user_id) or type(include_seen) is not bool:
            raise ValueError("Supply a nonempty string user_id and a boolean include_seen.")
        row = self.rows.get(user_id, {})
        if candidates is not None:
            if (not isinstance(candidates, list) or not 1 <= len(candidates) <= MAX_ITEMS
                    or not all(valid_id(i) and i in self.items for i in candidates)
                    or len(set(candidates)) != len(candidates)):
                raise ValueError("Supply a nonempty list of distinct known item IDs.")
        pool = set(self.items if candidates is None else candidates)
        if not include_seen:
            pool.difference_update(row)
        scores = defaultdict(float)
        if row and self.estimator == "item_cosine":
            # Multiply the sparse normalized item matrix by the user's profile first.
            profile = defaultdict(float)
            total = math.fsum(row.values())
            for i, weight in row.items():
                for u, w in self.items[i].items():
                    profile[u] += (weight / total) * (w / self.norms[i])
            for u, value in profile.items():
                for i, w in self.rows[u].items():
                    if i in pool:
                        scores[i] += value * (w / self.norms[i])
        else:
            scores.update({i: len(self.items[i]) / len(self.rows) for i in pool})
        # Quantize before tie breaking for stable ordering across platforms.
        ordered = sorted(pool, key=lambda i: (-round(scores[i], 12), -len(self.items[i]), i))
        return [dict(item_id=i, score=round(scores[i], 12)) for i in ordered[:k]]


def evaluate(train, test, estimator, k):
    index, baseline = Index(train, estimator), Index(train, "popularity")
    values = defaultdict(float)
    coverage = set()
    discounts = [1 / math.log2(r + 2) for r in range(k)]
    for user, relevant in test.items():
        ideal = sum(discounts[:len(relevant)])
        for key, engine in (("ndcg", index), ("baseline_ndcg", baseline)):
            ids = [r["item_id"] for r in engine.rank(user, None, k)]
            hits = [d for d, i in zip(discounts, ids) if i in relevant]
            values[key] += sum(hits) / ideal
            if key == "ndcg":
                coverage.update(ids)
                values["precision"] += len(hits) / k
                values["recall"] += len(hits) / len(relevant)
                values["hit_rate"] += bool(hits)
    return dict(train_rows=sum(map(len, train.values())), test_rows=sum(map(len, test.values())),
                evaluated_users=len(test), cold_users=len(test.keys() - train.keys()),
                unseen_items=sum(i not in index.items for row in test.values() for i in row),
                catalog_coverage=len(coverage)/len(index.items),
                **{key: val/len(test) for key, val in values.items()})


def fit(data, options):
    events, digest = data
    train, test = split(events, bool(options["time_column"]), options["test_size"], options["seed"])
    metrics = evaluate(train, test, options["estimator"], options["parameters"]["k"])
    state = histories(events)
    doc = dict(options, format=FORMAT, dataset_sha256=digest, metrics=metrics, state=state)
    return Index(state, options["estimator"]), doc


def query(doc, user_id, k=None, *, candidates=None, include_seen=False):
    if doc.get("format") != FORMAT:
        raise ValueError("Train a recommendation or ranking model first.")
    return Index(doc["state"], doc["estimator"]).rank(
        user_id, candidates, doc["parameters"]["k"] if k is None else k, include_seen)


def validate(doc):
    def require(condition):
        if not condition:
            raise ValueError("Invalid recommendation snapshot.")
    require(set(doc) == {"task", "format", "dataset_sha256", "metrics", "state", "parameters",
                         "estimator", "user_column", "item_column", "target", "time_column", "seed", "test_size"})
    require(doc["format"] == FORMAT and doc["task"] in TASKS and doc["estimator"] in MODELS)
    require(re.fullmatch("[a-f0-9]{64}", doc["dataset_sha256"]))
    columns(doc["user_column"], doc["item_column"], doc["target"], doc["time_column"])
    require(type(doc["seed"]) is int and 0 <= doc["seed"] < 2**32)
    require(type(doc["test_size"]) is float and 0 < doc["test_size"] < 1)
    require(isinstance(doc["parameters"], dict) and set(doc["parameters"]) == {"k"})
    check_k(doc["parameters"]["k"])
    state, m = doc["state"], doc["metrics"]
    require(isinstance(state, dict) and 2 <= len(state) <= MAX_USERS)
    items = set()
    for user, row in state.items():
        require(valid_id(user) and isinstance(row, dict) and 1 <= len(row) <= MAX_HISTORY)
        for i, w in row.items():
            require(valid_id(i) and type(w) is float and 1e-6 <= w <= 1e6 and (doc["target"] or w == 1.0))
            items.add(i)
    total = sum(map(len, state.values()))
    require(2 <= len(items) <= MAX_ITEMS and total <= MAX_PAIRS)
    counts = ("train_rows", "test_rows", "evaluated_users", "cold_users", "unseen_items")
    require(isinstance(m, dict) and set(m) == set(counts + QUALITY))
    require(all(type(m[key]) is int and 0 <= m[key] <= total for key in counts))
    require(m["train_rows"] > 0 and m["train_rows"] + m["test_rows"] == total)
    require(1 <= m["evaluated_users"] <= min(len(state), m["test_rows"]))
    require(m["cold_users"] <= m["evaluated_users"] and m["unseen_items"] <= m["test_rows"])
    require(all(type(m[key]) is float and 0 <= m[key] <= 1 for key in QUALITY))
    return doc
