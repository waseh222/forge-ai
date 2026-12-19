"""Run in examples/ with the ML extra. Each family gets two trials."""
from forgeai import ML

device = ML("devices.csv", "state", name="device_comparison")
device.train(model="auto_ensemble", cv=3, tune=True, max_trials=10)
for trial in device.selection["trials"]:
    print(trial["model"], trial["params"], round(trial["mean"], 4))
print("Selected", device.selection["best_model"], device.selection["best_params"])
print(device.evaluate())
print(device.feature_importance())
print(device.predict({"speed": 41, "pressure": 25, "mode": "quiet"}))
