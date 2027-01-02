# MLOps Engineering Portfolio | NYC Taxi Trip Duration

I use NYC taxi data to study how well trip duration models perform a month after training. This portfolio covers a scikit-learn baseline, a Python training job for XGBoost, MLflow experiment tracking and model registration.

[**XGBoost training script**](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/03-orchestration/duration-prediction.py) · [**MLflow experiments**](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/02-experiment-tracking/duration-prediction.ipynb) · [**Model registry**](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/02-experiment-tracking/mlflow-scenarios/scenario-2.ipynb)

> **Where does the baseline struggle?** Trips with pickup and drop-off pairs unseen during training made up **8.49% of validation trips** but accounted for **29.02% of total squared error**.

## How a training run works

The [command-line job](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/03-orchestration/duration-prediction.py#L92-L122) trains on one month of NYC green taxi records and validates on the following month, including the December-to-January transition.

| Engineering decision | Implementation |
| --- | --- |
| Keep validation independent | [Fit the feature encoder on training data](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/03-orchestration/duration-prediction.py#L40-L51) and reuse its column mapping for validation. |
| Control memory use | Encode pickup and drop-off pairs as sparse features. The January 2021 matrix has 73,908 rows and 13,221 columns. Its compressed sparse row (CSR) arrays occupy **1.97 MiB**. A dense float64 array would require **7.28 GiB**. |
| Track models and preprocessing together | [Log the XGBoost parameters, validation RMSE, fitted vectorizer and model](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/03-orchestration/duration-prediction.py#L54-L89) under one MLflow run. The job saves the [run ID](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/03-orchestration/run_id.txt) for downstream use. |

In GitHub Codespaces, training stopped with `SIGTERM` at the [notebook’s tree depth of 30](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/03-orchestration/duration-prediction.ipynb). Reducing [`max_depth` to 6](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/03-orchestration/duration-prediction.py#L59-L67) let the job finish. The effect on accuracy is still unmeasured.

## Where the baseline loses accuracy

The [green taxi notebook](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/02-experiment-tracking/duration-prediction.ipynb) fits linear regression on January 2021 trips and validates on February. It keeps trips lasting 1–60 minutes and uses the pickup/drop-off pair plus recorded trip distance.

For an unfamiliar pair, the encoder has no matching column. The baseline then relies on distance and the intercept. The additional experiment below tests whether keeping each zone as a separate feature helps when the pair is new.

| February validation group | Trips | Baseline RMSE | RMSE with added zone features |
| --- | ---: | ---: | ---: |
| Pair seen in January | 56,664 | 6.83 min | 6.82 min |
| Pair unseen in January | 5,257 | 14.34 min | 14.22 min |
| **All trips** | **61,921** | **7.76 min** | **7.73 min** |

Adding zone features reduced error on unfamiliar pairs by just 0.12 minutes. For future runs, I would track both the share of unfamiliar pairs and their RMSE. That would help distinguish a change in the mix of trips from a drop in accuracy within either group.

**Prediction timing matters.** The recorded distance becomes available after the trip. A pickup-time ETA service would need a route estimate available at pickup and a fresh evaluation using that input.

<details>
<summary><strong>Reproduce the error analysis from the two included Parquet files</strong></summary>

Run this standalone check from the repository root. It uses the [committed green taxi data](https://github.com/Akelyaporten/mlops-engineering-portfolio/tree/main/02-experiment-tracking/data) and needs no MLflow server. The group comparison and extra zone features are specific to this README. Both columns report root mean squared error (RMSE) for linear regression.

Tested with Python 3.12, pandas 2.2.3, NumPy 2.3.5, PyArrow 25.0.1 and scikit-learn 1.8.0.

```python
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression

def read_month(month):
    path = Path("02-experiment-tracking/data") / f"green_tripdata_2021-{month:02d}.parquet"
    df = pd.read_parquet(path)
    duration = (df.lpep_dropoff_datetime - df.lpep_pickup_datetime).dt.total_seconds() / 60
    df = df.assign(duration=duration).loc[duration.between(1, 60)].copy()
    zones = ["PULocationID", "DOLocationID"]
    df[zones] = df[zones].astype(str)
    df["PU_DO"] = df.PULocationID + "_" + df.DOLocationID
    return df

train, val = read_month(1), read_month(2)
unseen = ~val.PU_DO.isin(train.PU_DO).to_numpy()
print(f"Unseen pairs account for {unseen.mean():.2%} of validation trips")

for columns in [["PU_DO", "trip_distance"],
                ["PU_DO", "trip_distance", "PULocationID", "DOLocationID"]]:
    dv = DictVectorizer(sparse=True)
    X = dv.fit_transform(train[columns].to_dict("records"))
    if len(columns) == 2:
        size = X.data.nbytes + X.indices.nbytes + X.indptr.nbytes
        dense = X.shape[0] * X.shape[1] * X.dtype.itemsize
        print(f"{X.shape}: {size / 2**20:.2f} MiB sparse, {dense / 2**30:.2f} GiB dense")
    model = LinearRegression().fit(X, train.duration)
    prediction = model.predict(dv.transform(val[columns].to_dict("records")))
    errors = (val.duration.to_numpy() - prediction) ** 2
    print(columns)
    for name, group in [("All", errors), ("Seen", errors[~unseen]), ("Unseen", errors[unseen])]:
        print(f"{name}: {len(group):,} trips, RMSE {np.sqrt(group.mean()):.2f} min")
    print(f"Unseen share of squared error: {errors[unseen].sum() / errors.sum():.2%}")
```

</details>

## MLflow tracking and model registry

The [local tracking example](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/02-experiment-tracking/mlflow-scenarios/scenario-1.ipynb) writes runs to the filesystem. The [server example](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/02-experiment-tracking/mlflow-scenarios/scenario-2.ipynb) sends them to a local MLflow server backed by SQLite. SQLite holds the run metadata while the local filesystem holds the model files.

The server example registers an Iris classifier as version 1. Its [saved MLmodel file](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/02-experiment-tracking/mlflow-scenarios/artifacts_local/1/models/m-10641f78a0154942b4dadf0648a07ac4/artifacts/MLmodel) links the model back to the run and records the Python and scikit-learn versions. A separate [taxi registry exercise](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/02-experiment-tracking/model-registry.ipynb) illustrates how to compare model versions on a later month before deciding which one to promote.

<details>
<summary><strong>Run the monthly XGBoost job locally</strong></summary>

Use a separate environment for the script. Suggested packages include pandas, PyArrow, scikit-learn 1.4 or later, XGBoost 2.1.x and MLflow 3.1.x. The job downloads both months of Parquet data and expects a local tracking server on port 5000.

Start the server in one terminal.

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

From the repository root in another terminal, run the job in a separate working directory to keep its outputs isolated.

```bash
mkdir -p local-run
cd local-run
python ../03-orchestration/duration-prediction.py --year 2021 --month 1
cat run_id.txt
```

Open [MLflow](http://localhost:5000), select `nyc-taxi-experiment` and match the printed run ID. Inspect `rmse`, `max_depth`, the `preprocessor` artifact and the logged XGBoost model. The table above reports linear regression results.

</details>

## Project background

I adapted exercises from [DataTalks.Club’s MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) using [NYC Taxi and Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). The [introductory notebook](https://github.com/Akelyaporten/mlops-engineering-portfolio/blob/main/01-intro/homework.ipynb) uses a separate yellow taxi dataset with over three million January 2023 training trips. The monthly job runs on demand. Automated scheduling, production deployment and live monitoring are outside the current scope.
