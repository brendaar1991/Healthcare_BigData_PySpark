# Healthcare Big Data Analytics Using PySpark

**COMP 851 – Big Data Analytics**

**Team:** Brenda Arellano Romero and Begeline Saint Juste

## Project Overview

Evaluating Healthcare Data Migration Performance Using PySpark:
Delta Lake and Apache Iceberg.

This project uses healthcare data from Synthea to test big data
processing and machine learning.

We worked with 124,150 patient records and 3,188,675 encounter records.

## What We Tested

- PySpark vs. pandas processing performance
- Delta Lake vs. Apache Iceberg
- Spark partition performance
- Healthcare data quality and joins
- Decision tree machine learning using Scikit-Learn
- Spark MLlib decision trees
- Spark RDDs with distributed Scikit-Learn models
- Different RDD partition counts and model counts
- Hyperparameter optimization
- 10x2 nested cross-validation

## Machine Learning

We used patient age, latitude, and longitude to predict whether
a patient had an inpatient encounter.

We compared three machine learning approaches using an 80/20
train/test split, two-fold cross-validation for hyperparameter
tuning, and majority voting.

We tested tree depths of 5 and 10 and minimum leaf or node
sizes of 10 and 30.

We also ran a separate 10x2 nested cross-validation experiment
using 10 outer folds and two inner folds for all three approaches.

## Results

### 80/20 Train/Test Results

- Scikit-Learn accuracy: 70.10%
- Spark MLlib accuracy: 70.26%
- Spark RDD accuracy with three models: 70.10%
- Best RDD model-count test F1-score: 0.3891 with seven models

### 10x2 Nested Cross-Validation Results

| Metric | Scikit-Learn | Spark MLlib | Spark RDD |
|---|---|---|---|
| Accuracy | 69.80% | 69.88% | 69.80% |
| Precision | 56.61% | 57.31% | 56.61% |
| Recall | 27.28% | 26.06% | 27.28% |
| F1-score | 0.3678 | 0.3580 | 0.3678 |
| Average time per fold (s) | 2.798 | 8.153 | 2.008 |

Spark MLlib had the highest average accuracy, while Spark RDD
had the fastest average processing time.

These results came from tests on one computer using Spark
in local mode with two worker threads.

For Spark MLlib, missing values were filled using the outer
training data before inner cross-validation.

## Project Files

- `main.py` – Data processing, joins, and storage performance tests
- `mechine_learning.py` – Initial machine learning experiments
- `nested_cross_validation.py` – 10x2 nested cross-validation tests
- `results/` – Saved graphs and test results
- `requirements.txt` – Python packages needed for the project

## Dataset

We used the Synthea COVID-19 100K CSV dataset.

Download the dataset from the official Synthea website:

https://synthetichealth.github.io/downloads.html

Under Specialized Data Sets, select COVID-19 100K, CSV.

Extract the downloaded files and place them in:

`data/covid19_data/100k_synthea_covid19_csv/`

The folder should contain:

- patients.csv
- encounters.csv

The large dataset files are not included in this repository.

## How to Run

Install the Python packages:

```bash
python -m pip install -r requirements.txt
```

Run the data processing tests:

```bash
python main.py
```

Run the initial machine learning tests:

```bash
python mechine_learning.py
```

Run the nested cross-validation tests:

```bash
python nested_cross_validation.py
```

Some Spark, Delta Lake, and Iceberg tests may need additional
Java and Spark configuration.

## Saved Nested Cross-Validation Results

- `results/nested_cv_results.csv`
- `results/nested_cv_summary.csv`
- `results/nested_cv_spark_results.csv`
- `results/nested_cv_spark_summary.csv`