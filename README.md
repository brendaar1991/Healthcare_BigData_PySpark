
# Healthcare Big Data Analytics Using PySpark

**COMP 851 – Big Data Analytics**

**Team:** Brenda Arellano Romero and Begeline Saint Juste

## Project Overview

This project uses healthcare data from Synthea to test big data processing and machine learning.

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

## Machine Learning

We used patient age, latitude, and longitude to predict whether a patient had an inpatient encounter.

We compared three machine learning approaches using an 80/20 train/test split, two-fold cross-validation for hyperparameter tuning, and majority voting.

## Results

- Scikit-Learn accuracy: 70.10%
- Spark MLlib accuracy: 70.26%
- Spark RDD accuracy with three models: 70.10%
- Best RDD model-count test F1-score: 0.3891 with seven models

These results came from tests on one computer using Spark in local mode.

## Project Files

- `main.py` – Data processing, joins, and storage performance tests
- `machine_learning.py` – Machine learning experiments
- `results/` – Saved graphs and test results
- `requirements.txt` – Python packages needed for the project

## How to Run

Install the Python packages:

```bash
python -m pip install -r requirements.txt
```

Download the Synthea healthcare dataset and place the CSV files in:

`data/covid19_data/100k_synthea_covid19_csv/`

Run the machine learning tests:

```bash
python machine_learning.py
```

Run the data processing tests:

```bash
python main.py
```

Some Spark, Delta Lake, and Iceberg tests may need additional Java and Spark configuration.

## Dataset

Synthea synthetic healthcare data. The large dataset files are not included in this repository.
