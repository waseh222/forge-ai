"""Run from examples/ with the ml extra installed."""
from forgeai import ML

model = ML("hourly.csv", target="value", task="forecasting", time_column="time", name="hourly")
settings = dict(horizon=24, lags=24, season_length=24, cv=3, model="auto")
print("Backtest", model.cross_validate(**settings))
model.train(**settings)
print("Final holdout", model.evaluate())
for point in model.forecast(6):
    print(point["timestamp"], round(point["prediction"], 2))
