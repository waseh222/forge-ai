"""A single local service with persistent projects and a classifier."""
from forgeai import Forge, ML

model = ML("dataset.csv", target="label").train()
print(model.evaluate())
app = Forge.project("ProjectManager").crud("projects").model("trained_model")
print(app.test())
app.run()
