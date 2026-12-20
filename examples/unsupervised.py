"""Run in examples/ after installing the ml extra."""
from forgeai import ML

sample = {"level": 15, "load": None, "heat": 72, "vibration": 7, "mode": "idle"}
clusters = ML("sensors-mixed.csv", task="clustering", name="groups").train(n_clusters=3)
projection = ML("sensors-mixed.csv", task="dimensionality_reduction", name="axes").train(n_components=2)
detector = ML("sensors-mixed.csv", task="anomaly_detection", name="alerts").train(contamination=0.05)
print("Cluster", clusters.predict(sample))
print("PCA coordinates", projection.transform(sample))
print("Anomaly result", detector.predict(sample))
for fitted in (clusters, projection, detector):
    print(fitted.name, fitted.evaluate())
