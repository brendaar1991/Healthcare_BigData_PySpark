# Project: Evaluating Healthcare Data Migration Performance
# Using PySpark: Delta Lake and Apache Iceberg
# COMP 851
# Brenda Arellano Romero
# Begeline Saint Juste

import os

# Show fewer Spark warnings
os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
os.environ["SPARK_UI_ENABLED"] = "false"
os.environ["PYTHONWARNINGS"] = "ignore"
import urllib.request
import zipfile
from pathlib import Path


# Where we want to save the data
a = Path(__file__).parent / "data"
a.mkdir(exist_ok=True)

# Get the healthcare data
b = "https://mitre.box.com/shared/static/wk3560f962ozlg7sd2oj1zxk73ayqvm0.zip"

# Download the zip file
c = a / "covid19_100k.zip"
import ssl
import certifi

# Use the trusted certificates
x = ssl.create_default_context(cafile=certifi.where())

# Download the data if we don't have it
if not c.exists():
    with urllib.request.urlopen(b, context=x) as y:
        c.write_bytes(y.read())
    print("Download complete")

# Unzip the data if we haven't already
if not (a / "covid19_data").exists():
    with zipfile.ZipFile(c, "r") as x:
        x.extractall(a / "covid19_data")
    print("Files extracted")

from pyspark.sql import SparkSession

from delta import configure_spark_with_delta_pip

# Start Spark with Delta Lake
builder = SparkSession.builder \
    .appName("HealthcareBigData") \
    .master("local[2]") \
    .config("spark.driver.memory", "4g") \
    .config("spark.ui.enabled", "false") \
    .config("spark.sql.catalog.iceberg", "org.apache.iceberg.spark.SparkCatalog") \
    .config("spark.sql.catalog.iceberg.type", "hadoop") \
    .config("spark.sql.catalog.iceberg.warehouse", str(Path(__file__).parent / "data" / "iceberg_warehouse")) \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")

# Add Delta Lake and Iceberg
spark = configure_spark_with_delta_pip(
    builder,
    extra_packages=["org.apache.iceberg:iceberg-spark-runtime-4.0_2.13:1.10.1"]
).getOrCreate()
# Show fewer Spark messages
spark.sparkContext.setLogLevel("ERROR")

# Find the patient file
a = a / "covid19_data" / "100k_synthea_covid19_csv" / "patients.csv"

# Load the data
x = spark.read.option("header", True).option("inferSchema", True).csv(str(a))

# Check the data
print("Patient records:", x.count())
print("Columns:", len(x.columns))

# Show 5 patients
x.show(5)

from pyspark.sql.functions import col, sum as spark_sum, when

# Check missing values
a = x.select([
    spark_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c)
    for c in x.columns
]).first()

# Add up all missing values
b = sum(v or 0 for v in a)

# Check duplicates
c = x.count()
y = c - x.dropDuplicates().count()
z = c - x.dropDuplicates(["Id"]).count()

# Show results
print("Missing values:", b)
print("Duplicate rows:", y)
print("Duplicate patient IDs:", z)

# Load the encounter data
a = Path(__file__).parent / "data" / "covid19_data" / "100k_synthea_covid19_csv" / "encounters.csv"

y = spark.read.option("header", True).option("inferSchema", True).csv(str(a))

# Count the encounters
print("Total encounters:", y.count())

# Group encounters by type
z = y.groupBy("ENCOUNTERCLASS").count()

# Show the results
z.show()

# Match encounters with patients
a = x.select("Id", "BIRTHDATE")

b = y.join(a, y.PATIENT == a.Id, "inner")

# Count the matching records
print("Matched encounters:", b.count())

# Group the matched records
c = b.groupBy("ENCOUNTERCLASS").count()

# Show the results
c.show()

# Check how Spark runs the join
b.explain()

import pandas as pd
import time

# Load the same data
a = Path(__file__).parent / "data" / "covid19_data" / "100k_synthea_covid19_csv" / "encounters.csv"
d = pd.read_csv(a)

# Test PySpark 3 times
b = []

for i in range(3):
    s = time.perf_counter()
    y.groupBy("ENCOUNTERCLASS").count().collect()
    b.append(time.perf_counter() - s)

# Test pandas 3 times
c = []

for i in range(3):
    s = time.perf_counter()
    d.groupby("ENCOUNTERCLASS").size()
    c.append(time.perf_counter() - s)

# Show the average times
print("PySpark average:", round(sum(b) / 3, 3), "seconds")
print("pandas average:", round(sum(c) / 3, 3), "seconds")

# Test different data sizes
n = [100000, 500000, 1000000, 3000000]

# Save our results
p = []
q = []

for i in n:
    # Get the same data for both
    a = y.select("ENCOUNTERCLASS").limit(i).cache()
    print("Actual records:", a.count())
    b = a.toPandas()

    # Test PySpark 3 times
    x = []
    for j in range(3):
        s = time.perf_counter()
        a.groupBy("ENCOUNTERCLASS").count().collect()
        x.append(time.perf_counter() - s)

    # Test pandas 3 times
    z = []
    for j in range(3):
        s = time.perf_counter()
        b.groupby("ENCOUNTERCLASS").size()
        z.append(time.perf_counter() - s)

    # Get the averages
    x1 = sum(x) / 3
    x2 = sum(z) / 3

    p.append(x1)
    q.append(x2)

    print(i, "records")
    print("PySpark average:", round(x1, 3), "seconds")
    print("pandas average:", round(x2, 3), "seconds")

    a.unpersist()

import pandas as pd

# Save our test results
a = pd.DataFrame({
    "Records": n,
    "PySpark_seconds": p,
    "pandas_seconds": q
})

a.to_csv("performance_results.csv", index=False)
print("Results saved")

import matplotlib.pyplot as plt

# Our test results
a = n
b = p
c = q

# Make the graph
plt.plot(a, b, marker="o", label="PySpark")
plt.plot(a, c, marker="o", label="pandas")

plt.xlabel("Number of records")
plt.ylabel("Processing time (seconds)")
plt.title("PySpark vs pandas Processing Time")
plt.legend()
plt.grid(True)

# Save the graph
plt.savefig(str(Path(__file__).parent / "results" / "performance_comparison.png"))
plt.show()

# Test Delta Lake
from pathlib import Path

# Where we want to save the Delta data
a = Path(__file__).parent / "data" / "delta_encounters"

# Save the encounter data in Delta Lake
s = time.perf_counter()
y.write.format("delta").mode("overwrite").save(str(a))
print("Delta Lake write time:", round(time.perf_counter() - s, 3), "seconds")
print("Delta Lake data saved")

# Read the Delta data
b = spark.read.format("delta").load(str(a))

# Check the records
print("Original records:", y.count())
print("Delta Lake records:", b.count())

# Check if any records are missing
print("Record difference:", y.count() - b.count())

# Test Apache Iceberg

# Make a place to save the data
spark.sql("CREATE NAMESPACE IF NOT EXISTS iceberg.healthcare")

# Save the encounter data in Iceberg
s = time.perf_counter()
y.writeTo("iceberg.healthcare.encounters").using("iceberg").createOrReplace()
print("Iceberg write time:", round(time.perf_counter() - s, 3), "seconds")
print("Iceberg data saved")

# Read the Iceberg data
c = spark.table("iceberg.healthcare.encounters")

# Check the records
print("Original records:", y.count())
print("Iceberg records:", c.count())

# Check if any records are missing
print("Record difference:", y.count() - c.count())

import time

# Compare Delta Lake and Iceberg
# Use the same groupBy test for both

# Read Delta Lake data
a = spark.read.format("delta").load(
    str(Path(__file__).parent / "data" / "delta_encounters")
)

# Read Iceberg data
b = spark.table("iceberg.healthcare.encounters")

# Test Delta Lake 3 times
x = []

for i in range(3):
    s = time.perf_counter()
    a.groupBy("ENCOUNTERCLASS").count().collect()
    x.append(time.perf_counter() - s)

# Test Iceberg 3 times
y = []

for i in range(3):
    s = time.perf_counter()
    b.groupBy("ENCOUNTERCLASS").count().collect()
    y.append(time.perf_counter() - s)

# Show average times
print("Delta Lake average:", round(sum(x) / 3, 3), "seconds")
print("Iceberg average:", round(sum(y) / 3, 3), "seconds")

# Save Delta Lake and Iceberg results
a = pd.DataFrame({
    "Format": ["Delta Lake", "Apache Iceberg"],
    "Average_seconds": [sum(x) / 3, sum(y) / 3]
})

a.to_csv("delta_iceberg_results.csv", index=False)
print("Delta Lake and Iceberg results saved")

# Make the graph
plt.figure()
plt.bar(a["Format"], a["Average_seconds"])

plt.xlabel("Data format")
plt.ylabel("Processing time (seconds)")
plt.title("Delta Lake vs Apache Iceberg")

# Save the graph
plt.savefig("delta_iceberg_comparison.png")
plt.show()

# Test different partition sizes
print("\nTesting Spark partitions")

x = [2, 4, 8, 16]
z = []

for i in x:
    a = spark.read.option("header", True).option("inferSchema", True).csv(
        str(Path(__file__).parent / "data" / "covid19_data" / "100k_synthea_covid19_csv" / "encounters.csv")
    ).repartition(i).cache()
    a.count()

    t = []

    for j in range(3):
        s = time.time()
        a.groupBy("ENCOUNTERCLASS").count().collect()
        t.append(time.time() - s)

    z.append((i, a.rdd.getNumPartitions(), sum(t) / len(t)))
    a.unpersist()

for i in z:
    print("Partitions:", i[0], "Actual:", i[1], "Average time:", round(i[2], 3))

# Test how long the join takes
print("\nTesting join processing time")

a = spark.read.option("header", True).csv(
    str(Path(__file__).parent / "data" / "covid19_data" / "100k_synthea_covid19_csv" / "patients.csv")
)

b = spark.read.option("header", True).csv(
    str(Path(__file__).parent / "data" / "covid19_data" / "100k_synthea_covid19_csv" / "encounters.csv")
)

t = []

for i in range(3):
    s = time.perf_counter()

    c = b.join(a.select("Id"), b["PATIENT"] == a["Id"], "inner")
    c.count()

    t.append(time.perf_counter() - s)

print("Join average:", round(sum(t) / len(t), 3), "seconds")

# Test how long the pandas join takes
print("\nTesting pandas join")

a = Path(__file__).parent / "data" / "covid19_data" / "100k_synthea_covid19_csv"

b = pd.read_csv(a / "patients.csv", usecols=["Id"])
c = pd.read_csv(a / "encounters.csv", usecols=["PATIENT"])

t = []

for i in range(3):
    s = time.perf_counter()

    d = c.merge(b, left_on="PATIENT", right_on="Id", how="inner")
    len(d)

    t.append(time.perf_counter() - s)

print("Pandas join average:", round(sum(t) / len(t), 3), "seconds")
print("Matched encounters:", len(d))

# Extra tests for the final report

import os
import time
import pandas as pd
from pathlib import Path
from pyspark.sql import functions as F

# Get the patient and encounter files
p = Path(__file__).parent / "data" / "covid19_data" / "100k_synthea_covid19_csv" / "patients.csv"
e = Path(__file__).parent / "data" / "covid19_data" / "100k_synthea_covid19_csv" / "encounters.csv"

# Load the data
patients = spark.read.option("header", True).option("inferSchema", True).csv(str(p))
encounters = spark.read.option("header", True).option("inferSchema", True).csv(str(e))

# 1. Show the table columns
print("\nTEST 1: TABLE SCHEMAS")

print("Patient columns:")
patients.printSchema()

print("Encounter columns:")
encounters.printSchema()


# 2. Time the Spark data quality checks
print("\nTEST 2: SPARK DATA QUALITY TIME")

t = []

for i in range(3):
    s = time.perf_counter()

    patients.select([
        F.sum(F.col(c).isNull().cast("int")).alias(c)
        for c in patients.columns
    ]).collect()

    patients.count()
    patients.dropDuplicates().count()
    patients.dropDuplicates(["Id"]).count()

    t.append(time.perf_counter() - s)

print("Spark data quality average:", round(sum(t) / len(t), 3), "seconds")


# 3. Compare the same checks in pandas
print("\nTEST 3: PANDAS DATA QUALITY TIME")

pd_patients = pd.read_csv(p)

t = []

for i in range(3):
    s = time.perf_counter()

    pd_patients.isnull().sum()
    len(pd_patients)
    len(pd_patients.drop_duplicates())
    len(pd_patients.drop_duplicates(subset=["Id"]))

    t.append(time.perf_counter() - s)

print("Pandas data quality average:", round(sum(t) / len(t), 3), "seconds")


# 4. Check that Spark and pandas give the same grouping results
print("\nTEST 4: CHECK GROUPING RESULTS")

pd_encounters = pd.read_csv(e)

a = encounters.groupBy("ENCOUNTERCLASS").count().collect()

b = pd_encounters.groupby("ENCOUNTERCLASS").size()

spark_counts = {i["ENCOUNTERCLASS"]: i["count"] for i in a}
pandas_counts = b.to_dict()

print("Spark results:", spark_counts)
print("Pandas results:", pandas_counts)
print("Results match:", spark_counts == pandas_counts)


# 5. Measure the full process in Spark
print("\nTEST 5: COMPLETE SPARK PROCESS")

t = []

for i in range(3):
    s = time.perf_counter()

    patients.select([
        F.sum(F.col(c).isNull().cast("int")).alias(c)
        for c in patients.columns
    ]).collect()

    patients.dropDuplicates().count()
    patients.dropDuplicates(["Id"]).count()

    a = encounters.join(
        patients.select("Id"),
        encounters["PATIENT"] == patients["Id"],
        "inner"
    )

    a.groupBy("ENCOUNTERCLASS").count().collect()

    t.append(time.perf_counter() - s)

print("Complete Spark average:", round(sum(t) / len(t), 3), "seconds")


# 6. Measure the same process in pandas
print("\nTEST 6: COMPLETE PANDAS PROCESS")

t = []

for i in range(3):
    s = time.perf_counter()

    pd_patients.isnull().sum()
    pd_patients.drop_duplicates()
    pd_patients.drop_duplicates(subset=["Id"])

    a = pd_encounters.merge(
        pd_patients[["Id"]],
        left_on="PATIENT",
        right_on="Id",
        how="inner"
    )

    a.groupby("ENCOUNTERCLASS").size()

    t.append(time.perf_counter() - s)

print("Complete pandas average:", round(sum(t) / len(t), 3), "seconds")


# 7. Compare storage sizes
print("\nTEST 7: STORAGE SIZE")

def get_size(p):
    x = 0

    for root, dirs, files in os.walk(p):
        for f in files:
            x += os.path.getsize(os.path.join(root, f))

    return round(x / (1024 * 1024), 2)


# Use the folders created by the existing Delta and Iceberg tests
print("Check the Delta Lake and Iceberg output folder sizes.")
print("CSV source size:", get_size(e.parent), "MB")


# 8. Check the original Spark partitions
print("\nTEST 8: ORIGINAL PARTITION COUNT")

print("Patient partitions:", patients.rdd.getNumPartitions())
print("Encounter partitions:", encounters.rdd.getNumPartitions())


print("\nAll extra tests finished")

# Make graphs for the final report

import matplotlib.pyplot as plt
import os
import time
from pathlib import Path

# Save all graphs in one folder
out = Path(__file__).parent / "results"
out.mkdir(exist_ok=True)

# Graph 1: Spark partitions
x = [2, 4, 8, 16]
y = [0.121, 0.115, 0.116, 0.132]

plt.figure(figsize=(7, 4))
plt.plot(x, y, marker="o")
plt.xticks(x)
plt.xlabel("Number of partitions")
plt.ylabel("Average time (seconds)")
plt.title("Spark Performance by Partition Count")
plt.grid(True)
plt.tight_layout()
plt.savefig(out / "partition_performance.png", dpi=300)
plt.show()


# Graph 2: Join and data quality tests
x = ["Data Quality", "Join"]
a = [0.965, 1.507]
b = [0.137, 0.192]

import numpy as np

z = np.arange(len(x))
w = 0.35

plt.figure(figsize=(7, 4))
plt.bar(z - w / 2, a, w, label="PySpark")
plt.bar(z + w / 2, b, w, label="pandas")
plt.xticks(z, x)
plt.ylabel("Average time (seconds)")
plt.title("PySpark vs pandas: Data Quality and Join")
plt.legend()
plt.tight_layout()
plt.savefig(out / "quality_join_comparison.png", dpi=300)
plt.show()


# Graph 3: Complete process
x = ["PySpark", "pandas"]
y = [2.444, 0.457]

plt.figure(figsize=(6, 4))
plt.bar(x, y)
plt.ylabel("Average time (seconds)")
plt.title("Complete Processing Time")
plt.tight_layout()
plt.savefig(out / "complete_processing.png", dpi=300)
plt.show()


# Measure Delta Lake and Iceberg storage sizes
print("\nTEST 9: STORAGE COMPARISON")

def size_mb(p):
    n = 0

    for root, dirs, files in os.walk(p):
        for f in files:
            n += os.path.getsize(os.path.join(root, f))

    return round(n / (1024 * 1024), 2)


# Look for the storage folders
for p in Path(__file__).parent.rglob("*"):
    if p.is_dir() and (
        p.name.lower().startswith("delta")
        or p.name.lower().startswith("iceberg")
    ):
        print(p, size_mb(p), "MB")


print("\nExtra graphs saved in results folder")

# Compare how long saving the data took
x = ["Delta Lake", "Apache Iceberg"]
y = [10.399, 8.301]

plt.figure(figsize=(7, 5))
plt.bar(x, y)
plt.ylabel("Write Time (seconds)")
plt.title("Delta Lake vs. Apache Iceberg Write Time")

for i in range(len(x)):
    plt.text(i, y[i] + 0.1, str(y[i]), ha="center")

plt.ylim(0, 12)
plt.tight_layout()
plt.savefig("results/storage_write_comparison.png")
plt.show()

# Stop Spark
spark.stop()