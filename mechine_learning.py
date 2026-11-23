
import os
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier as SparkTree
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


# set up our files
os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

a = Path(__file__).parent
data = a / "data" / "covid19_data" / "100k_synthea_covid19_csv"
out = a / "results"
out.mkdir(exist_ok=True)

print("Starting healthcare machine learning tests...")

# load our healthcare data
x = pd.read_csv(data / "patients.csv")
y = pd.read_csv(data / "encounters.csv", usecols=["PATIENT", "ENCOUNTERCLASS"])

print("Patients:", len(x))
print("Encounters:", len(y))

# 1 means the patient had an inpatient visit
b = set(y.loc[y["ENCOUNTERCLASS"].str.lower() == "inpatient", "PATIENT"].dropna())
x["label"] = x["Id"].isin(b).astype(int)

print("\nClassification target:")
print(x["label"].value_counts())

# get our numeric columns
x["BIRTHDATE"] = pd.to_datetime(x["BIRTHDATE"], errors="coerce")
x["AGE"] = ((pd.Timestamp("2020-01-01") - x["BIRTHDATE"]).dt.days / 365.25).clip(lower=0)

cols = ["AGE", "LAT", "LON"]

for c in cols:
    x[c] = pd.to_numeric(x[c], errors="coerce")

x[cols] = x[cols].replace([np.inf, -np.inf], np.nan)

train, test = train_test_split(
    x[cols + ["label"]],
    test_size=0.20,
    random_state=42,
    stratify=x["label"]
)

imp = SimpleImputer(strategy="median")

a_train = pd.DataFrame(imp.fit_transform(train[cols]), columns=cols)
a_test = pd.DataFrame(imp.transform(test[cols]), columns=cols)

b_train = train["label"].to_numpy()
b_test = test["label"].to_numpy()

print("\nTraining records:", len(a_train))
print("Testing records:", len(a_test))

# keep our test settings
params = {
    "max_depth": [5, 10],
    "min_samples_leaf": [10, 30]
}

settings = {
    "dataset": "Synthea healthcare data",
    "target": "Had at least one inpatient encounter",
    "features": cols,
    "train_test_split": "80/20",
    "inner_folds": 2,
    "models": 3,
    "hyperparameters": {
        "max_depth": "Limits how deep the tree can grow",
        "min_samples_leaf": "Minimum records allowed in a leaf",
        "criterion": "Measures how the tree chooses splits; default is gini"
    },
    "tested_values": params,
    "spark_mode": "local[2]",
    "timing": "Model tuning, training and prediction only; excludes file loading and preprocessing"
}

with open(out / "ml_settings.json", "w") as f:
    json.dump(settings, f, indent=4)

results = []
best = []

# check all our scores
def check(name, p, t, n, m):
    a = accuracy_score(b_test, p)
    b = precision_score(b_test, p, zero_division=0)
    c = recall_score(b_test, p, zero_division=0)
    d = f1_score(b_test, p, zero_division=0)

    print("\n" + name)
    print("Accuracy:", round(a, 4))
    print("Precision:", round(b, 4))
    print("Recall:", round(c, 4))
    print("F1-score:", round(d, 4))
    print("Time:", round(t, 3), "seconds")

    results.append({
        "Approach": name,
        "Partitions": n,
        "Models": m,
        "Accuracy": a,
        "Precision": b,
        "Recall": c,
        "F1": d,
        "Time_seconds": t
    })


# compare against guessing the most common class
p = np.full(len(b_test), np.bincount(b_train).argmax())
check("Baseline", p, 0, 1, 0)

# approach 1 - train 3 scikit-learn models
print("\nAPPROACH 1: SCIKIT-LEARN")

s = time.perf_counter()
preds = []

for i in range(3):
    print("Training Scikit-Learn model", i + 1)

    rng = np.random.default_rng(42 + i)
    z = rng.choice(len(a_train), len(a_train), replace=True)

    model = DecisionTreeClassifier(random_state=42 + i)
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)

    search = GridSearchCV(
        model,
        params,
        cv=cv,
        scoring="accuracy",
        n_jobs=1
    )

    search.fit(a_train.iloc[z], b_train[z])
    preds.append(search.predict(a_test))

    best.append({
        "Approach": "Scikit-Learn",
        "Model": i + 1,
        **search.best_params_
    })

    print("Best settings:", search.best_params_)

p = (np.sum(np.array(preds), axis=0) >= 2).astype(int)
t = time.perf_counter() - s

check("Scikit-Learn", p, t, 1, 3)

# start spark on our computer
spark = (
    SparkSession.builder
    .appName("HealthcareMachineLearning")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

a_train["label"] = b_train
a_test["label"] = b_test

a_train["row_id"] = np.arange(len(a_train))
a_test["row_id"] = np.arange(len(a_test))

train_spark = spark.createDataFrame(a_train)
test_spark = spark.createDataFrame(a_test)

assembler = VectorAssembler(inputCols=cols, outputCol="features")

train_spark = assembler.transform(train_spark).select(
    "row_id", "features", "label"
).cache()

test_spark = assembler.transform(test_spark).select(
    "row_id", "features", "label"
).cache()

train_spark.count()
test_spark.count()

# approach 2 - train 3 spark mllib models
print("\nAPPROACH 2: SPARK MLLIB")

s = time.perf_counter()
preds = []

evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

for i in range(3):
    print("Training Spark MLlib model", i + 1)

    model = SparkTree(
        labelCol="label",
        featuresCol="features",
        seed=42 + i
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
        evaluator=evaluator,
        numFolds=2,
        parallelism=1,
        seed=42 + i
    )

    sample = train_spark.sample(
        withReplacement=True,
        fraction=1.0,
        seed=42 + i
    )

    fitted = cv.fit(sample)

    z = (
        fitted.bestModel
        .transform(test_spark)
        .select("row_id", "prediction")
        .orderBy("row_id")
        .toPandas()
    )

    preds.append(z["prediction"].to_numpy())

    best.append({
        "Approach": "Spark MLlib",
        "Model": i + 1,
        "max_depth": fitted.bestModel.getMaxDepth(),
        "min_samples_leaf": fitted.bestModel.getMinInstancesPerNode()
    })

    print("Best depth:", fitted.bestModel.getMaxDepth())

p = (np.sum(np.array(preds), axis=0) >= 2).astype(int)
t = time.perf_counter() - s

check("Spark MLlib", p, t, train_spark.rdd.getNumPartitions(), 3)

# approach 3 - use rdds to train scikit-learn models
print("\nAPPROACH 3: SPARK RDD")

shared_x = spark.sparkContext.broadcast(a_train[cols].to_numpy())
shared_y = spark.sparkContext.broadcast(b_train)
shared_test = spark.sparkContext.broadcast(a_test[cols].to_numpy())

def train_rdd(i):
    x = shared_x.value
    y = shared_y.value

    rng = np.random.default_rng(42 + i)
    z = rng.choice(len(x), len(x), replace=True)

    model = DecisionTreeClassifier(random_state=42 + i)
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)

    search = GridSearchCV(
        model,
        params,
        cv=cv,
        scoring="accuracy",
        n_jobs=1
    )

    search.fit(x[z], y[z])
    p = search.predict(shared_test.value)

    return i, p.tolist(), search.best_params_

# change partitions and keep 3 models
for n in [2, 4, 8]:
    print("\nTesting", n, "RDD partitions with 3 models")

    s = time.perf_counter()

    rdd = spark.sparkContext.parallelize([0, 1, 2], n)
    preds = sorted(rdd.map(train_rdd).collect(), key=lambda x: x[0])

    z = np.array([i[1] for i in preds])
    p = (np.sum(z, axis=0) >= 2).astype(int)

    t = time.perf_counter() - s
    check("Spark RDD " + str(n), p, t, n, 3)

    for i in preds:
        best.append({
            "Approach": "Spark RDD " + str(n),
            "Model": i[0] + 1,
            **i[2]
        })

# now change how many models we train
for m in [3, 5, 7]:
    print("\nTesting", m, "RDD models")

    s = time.perf_counter()

    rdd = spark.sparkContext.parallelize(list(range(m)), 4)
    preds = sorted(rdd.map(train_rdd).collect(), key=lambda x: x[0])

    z = np.array([i[1] for i in preds])
    p = (np.sum(z, axis=0) >= (m // 2 + 1)).astype(int)

    t = time.perf_counter() - s
    check("RDD " + str(m) + " Models", p, t, 4, m)

# save our results
df = pd.DataFrame(results)
df.to_csv(out / "machine_learning_results.csv", index=False)

pd.DataFrame(best).to_csv(
    out / "ml_best_settings.csv",
    index=False
)

print("\nFINAL RESULTS:")
print(df.to_string(index=False))

# accuracy graph
plt.figure(figsize=(10, 5))
plt.bar(df["Approach"], df["Accuracy"])
plt.ylabel("Accuracy")
plt.title("Healthcare Classification Accuracy")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(out / "ml_accuracy.png", dpi=300)
plt.close()

# processing time graph
d = df[df["Approach"] != "Baseline"]

plt.figure(figsize=(10, 5))
plt.bar(d["Approach"], d["Time_seconds"])
plt.ylabel("Time (seconds)")
plt.title("Machine Learning Processing Time")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(out / "ml_processing_time.png", dpi=300)
plt.close()

# compare partitions
r = df[df["Approach"].str.startswith("Spark RDD")]

plt.figure(figsize=(7, 4))
plt.plot(r["Partitions"], r["Accuracy"], marker="o")
plt.xticks(r["Partitions"])
plt.xlabel("RDD Partitions")
plt.ylabel("Accuracy")
plt.title("RDD Partitions vs Accuracy")
plt.grid(True)
plt.tight_layout()
plt.savefig(out / "rdd_partition_accuracy.png", dpi=300)
plt.close()

# compare model counts
r = df[df["Approach"].str.startswith("RDD ")]

plt.figure(figsize=(7, 4))
plt.plot(r["Models"], r["Accuracy"], marker="o")
plt.xticks(r["Models"])
plt.xlabel("Number of Models")
plt.ylabel("Accuracy")
plt.title("RDD Model Count vs Accuracy")
plt.grid(True)
plt.tight_layout()
plt.savefig(out / "rdd_model_accuracy.png", dpi=300)
plt.close()

# compare f1-scores
plt.figure(figsize=(10, 5))
plt.bar(df["Approach"], df["F1"])
plt.ylabel("F1-score")
plt.title("Healthcare Classification F1-score")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(out / "ml_f1_score.png", dpi=300)
plt.close()

# clean up
shared_x.unpersist()
shared_y.unpersist()
shared_test.unpersist()

train_spark.unpersist()
test_spark.unpersist()

spark.stop()

print("\nAll machine learning tests finished!")
print("Results saved in the results folder.")
