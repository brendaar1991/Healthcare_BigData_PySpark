import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# set up our files
a = Path(__file__).parent
data = a / "data" / "covid19_data" / "100k_synthea_covid19_csv"
out = a / "results"
out.mkdir(exist_ok=True)

# load our data
x = pd.read_csv(data / "patients.csv")
y = pd.read_csv(data / "encounters.csv",
                usecols=["PATIENT", "ENCOUNTERCLASS"])

# check which patients had an inpatient visit
b = set(y.loc[y["ENCOUNTERCLASS"].str.lower() == "inpatient",
              "PATIENT"].dropna())

x["label"] = x["Id"].isin(b).astype(int)

# get our features
x["BIRTHDATE"] = pd.to_datetime(x["BIRTHDATE"], errors="coerce")
x["AGE"] = ((pd.Timestamp("2020-01-01") -
             x["BIRTHDATE"]).dt.days / 365.25).clip(lower=0)

cols = ["AGE", "LAT", "LON"]

for c in cols:
    x[c] = pd.to_numeric(x[c], errors="coerce")

x[cols] = x[cols].replace([np.inf, -np.inf], np.nan)

a1 = x[cols]
b1 = x["label"].to_numpy()

# same settings from our previous tests
params = {
    "tree__max_depth": [5, 10],
    "tree__min_samples_leaf": [10, 30]
}

# set up the 10 outer folds
outer = StratifiedKFold(
    n_splits=10, shuffle=True, random_state=42
)

results = []

print("Starting 10x2 nested cross-validation")
print("Patient records:", len(x))

t = time.perf_counter()

# go through each fold
for i, (a, b) in enumerate(outer.split(a1, b1), 1):

    print("\nRunning fold", i, "of 10")

    s = time.perf_counter()

    # split the data
    x_train = a1.iloc[a]
    x_test = a1.iloc[b]
    y_train = b1[a]
    y_test = b1[b]

    preds = []

    # train our 3 models
    for j in range(3):

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("tree", DecisionTreeClassifier(random_state=42 + j))
        ])

        # use 2 inner folds to find the best settings
        inner = StratifiedKFold(
            n_splits=2, shuffle=True, random_state=42 + j
        )

        search = GridSearchCV(
            model,
            params,
            cv=inner,
            scoring="accuracy",
            n_jobs=1
        )

        search.fit(x_train, y_train)
        preds.append(search.predict(x_test))

        print("Model", j + 1, search.best_params_)

    # majority voting
    p = (np.sum(preds, axis=0) >= 2).astype(int)

    # save our scores
    results.append({
        "Fold": i,
        "Accuracy": accuracy_score(y_test, p),
        "Precision": precision_score(y_test, p, zero_division=0),
        "Recall": recall_score(y_test, p, zero_division=0),
        "F1": f1_score(y_test, p, zero_division=0),
        "Time_seconds": time.perf_counter() - s
    })

    print("Accuracy:", round(results[-1]["Accuracy"], 4))
    print("F1-score:", round(results[-1]["F1"], 4))

# save all results
df = pd.DataFrame(results)
df.to_csv(out / "nested_cv_results.csv", index=False)

# get our average scores
summary = df.drop(columns=["Fold"]).agg(["mean", "std"])
summary.to_csv(out / "nested_cv_summary.csv")

print("\nFINAL RESULTS")
print(df.round(4))

print("\nAVERAGE RESULTS")
print(summary.round(4))

print("\nTotal time:", round(time.perf_counter() - t, 3), "seconds")
print("All nested cross-validation tests finished!")

print("All nested cross-validation tests finished!")

import os

from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier as SparkTree
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# start spark
os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

spark = (
    SparkSession.builder
    .appName("NestedCrossValidation")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

results = []

# save our scores
def check(name, i, y, p, t):
    results.append({
        "Approach": name,
        "Fold": i,
        "Accuracy": accuracy_score(y, p),
        "Precision": precision_score(y, p, zero_division=0),
        "Recall": recall_score(y, p, zero_division=0),
        "F1": f1_score(y, p, zero_division=0),
        "Time_seconds": t
    })

    print(name)
    print("Accuracy:", round(results[-1]["Accuracy"], 4))
    print("F1-score:", round(results[-1]["F1"], 4))


# go through the 10 outer folds
for i, (a, b) in enumerate(outer.split(a1, b1), 1):

    print("\nSpark fold", i, "of 10")

    x_train = a1.iloc[a]
    x_test = a1.iloc[b]
    y_train = b1[a]
    y_test = b1[b]

    # fill missing values using training data
    imp = SimpleImputer(strategy="median")

    x1 = pd.DataFrame(
        imp.fit_transform(x_train), columns=cols
    )

    x2 = pd.DataFrame(
        imp.transform(x_test), columns=cols
    )

    x1["label"] = y_train
    x2["label"] = y_test

    x1["row_id"] = np.arange(len(x1))
    x2["row_id"] = np.arange(len(x2))

    assembler = VectorAssembler(
        inputCols=cols,
        outputCol="features"
    )

    train_spark = assembler.transform(
        spark.createDataFrame(x1)
    ).cache()

    test_spark = assembler.transform(
        spark.createDataFrame(x2)
    ).cache()

    train_spark.count()
    test_spark.count()

    # approach 2 - spark mllib
    s = time.perf_counter()
    preds = []

    for j in range(3):

        model = SparkTree(
            labelCol="label",
            featuresCol="features",
            seed=42 + j
        )

        grid = (
            ParamGridBuilder()
            .addGrid(model.maxDepth, [5, 10])
            .addGrid(model.minInstancesPerNode, [10, 30])
            .build()
        )

        cv = CrossValidator(
            estimator=model,
            estimatorParamMaps=grid,
            evaluator=MulticlassClassificationEvaluator(
                labelCol="label",
                metricName="accuracy"
            ),
            numFolds=2,
            parallelism=1,
            seed=42 + j
        )

        fitted = cv.fit(train_spark)

        p = (
            fitted.bestModel.transform(test_spark)
            .select("row_id", "prediction")
            .orderBy("row_id")
            .toPandas()["prediction"]
            .to_numpy()
        )

        preds.append(p)

    p = (np.sum(preds, axis=0) >= 2).astype(int)

    check(
        "Spark MLlib", i, y_test, p,
        time.perf_counter() - s
    )

    # approach 3 - spark rdd
    bx = spark.sparkContext.broadcast(
        x_train.to_numpy()
    )

    by = spark.sparkContext.broadcast(y_train)

    bt = spark.sparkContext.broadcast(
        x_test.to_numpy()
    )

    def train_rdd(j):

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("tree", DecisionTreeClassifier(
                random_state=42 + j
            ))
        ])

        cv = StratifiedKFold(
            n_splits=2,
            shuffle=True,
            random_state=42 + j
        )

        search = GridSearchCV(
            model,
            {
                "tree__max_depth": [5, 10],
                "tree__min_samples_leaf": [10, 30]
            },
            cv=cv,
            scoring="accuracy",
            n_jobs=1
        )

        search.fit(bx.value, by.value)

        return search.predict(bt.value).tolist()

    s = time.perf_counter()

    preds = (
        spark.sparkContext
        .parallelize([0, 1, 2], 4)
        .map(train_rdd)
        .collect()
    )

    p = (np.sum(preds, axis=0) >= 2).astype(int)

    check(
        "Spark RDD", i, y_test, p,
        time.perf_counter() - s
    )

    # clean up
    bx.unpersist()
    by.unpersist()
    bt.unpersist()

    train_spark.unpersist()
    test_spark.unpersist()

# save spark results
df = pd.DataFrame(results)

df.to_csv(
    out / "nested_cv_spark_results.csv",
    index=False
)

# get average scores
summary = df.groupby("Approach")[
    ["Accuracy", "Precision", "Recall",
     "F1", "Time_seconds"]
].agg(["mean", "std"])

summary.to_csv(
    out / "nested_cv_spark_summary.csv"
)

print("\nFINAL SPARK RESULTS")
print(df.round(4))

print("\nAVERAGE SPARK RESULTS")
print(summary.round(4).to_string())

spark.stop()

print("\nAll Spark nested cross-validation tests finished!")