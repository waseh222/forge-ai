from forgeai import Forge

app = Forge.project("PredictionAPI")
app.model("trained_model")
app.api()
print(app.test())
app.run()
