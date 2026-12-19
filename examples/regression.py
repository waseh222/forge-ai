"""Run from examples/ after installing the ML and API extras."""
from forgeai import Forge, ML

model = ML("housing.csv", target="price", task="regression", name="housing").train()
print(model.evaluate())
print(model.predict({"area": 115, "zone": "North", "age": None, "style": "loft"}))
app = Forge.project("Housing").model("housing").crud("projects")
print(app.test())
app.run()
