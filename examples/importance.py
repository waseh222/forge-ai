"""Run in examples/ with the ML extra. Report permutation effects in price units."""
from forgeai import ML

housing = ML("housing.csv", "price", task="regression", name="housing_vote")
housing.train(model="ensemble", cv=3, grid={"ensemble": [12, 24]})
print(housing.evaluate())
impacts = housing.feature_importance("permutation", repeats=5)
print("Column         Native share    Increase in holdout RMSE")
for column, share in housing.feature_importance().items():
    print(f"{column:15} {share:10.2%} {impacts[column]:25,.2f}")
