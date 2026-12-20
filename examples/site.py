"""Run from any directory with the ml and api extras installed."""
from pathlib import Path

from forgeai import ML

if __name__ == "__main__":
    model = ML(Path(__file__).with_name("hourly.csv"), "value", task="forecasting",
               time_column="time", name="hourly_demand")
    model.train(horizon=24, season_length=24, lags=24)
    model.create_site()
