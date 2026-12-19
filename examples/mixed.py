"""Classification with missing inputs and a category never seen during training."""
from forgeai import ML

model = ML("churn.csv", target="label", name="churn").train()
print(model.evaluate())
print(model.predict({"months": 19, "plan": "trial", "tickets": None, "region": "East"}))
