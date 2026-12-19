from forgeai import ML

model = ML("dataset.csv", target="label")
model.train()
print(model.evaluate())
print(model.export_code("sklearn"))
