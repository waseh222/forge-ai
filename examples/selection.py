"""Run in examples/ with the ML extra. The first call writes no model."""
from forgeai import ML

device = ML("devices.csv", "state", name="device")
print(device.cross_validate(cv=3))
device.train(cv=3, model="auto", tune=True, max_trials=6)
print(device.selection)
print(device.evaluate())
print(device.predict({"speed": 41, "pressure": 25, "mode": "quiet"}))
