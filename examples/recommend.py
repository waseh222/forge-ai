"""Train a recommender from the bundled interaction log."""
from pathlib import Path

from forgeai import ML

if __name__ == "__main__":
    model = ML(Path(__file__).with_name("interactions.csv"), task="recommendation", name="catalog")
    model.train(k=3)
    print(model.evaluate())
    print(model.recommend("u1"))
    print(model.rank("u1", ["fern", "orbit", "lunar"]))
    print(model.recommend("new-user"))
    model.create_site()
