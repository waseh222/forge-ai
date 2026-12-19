"""Compare a custom regression grid using development-fold MAE."""
from forgeai import ML

housing = ML("housing.csv", "price", task="regression", name="tuned_housing")
housing.train(cv=4, model="auto", scoring="mae",
              grid={"ridge": [0.1, 1, 10], "tree": [3, 6, 9]})
print(housing.selection["best_model"], housing.selection["best_params"])
print(housing.evaluate())
