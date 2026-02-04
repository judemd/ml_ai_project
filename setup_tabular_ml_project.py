#!/usr/bin/env python3
"""Setup script to reconstruct the tabular ML project template.

This script creates a complete copy of the tabular machine learning project
template in the current working directory. It writes out all Python modules,
configuration files, tests, and notebooks, and generates a synthetic CSV
dataset for experimentation and testing. Once executed, the resulting
``tabular_ml_project`` directory can be used just like the original project
repository: you can run the command‑line pipeline, open the notebooks, or
run the pytest suite to verify functionality.

Usage:
    python setup_tabular_ml_project.py

Running the script multiple times will overwrite existing files in the
``tabular_ml_project`` directory. Make sure you have backups of any
modifications before re‑running.
"""

from __future__ import annotations

import pathlib
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


def write_file(base_dir: pathlib.Path, relative_path: str, content: str) -> None:
    """Write a text file relative to ``base_dir`` with the provided content.

    Parameters
    ----------
    base_dir : pathlib.Path
        The root directory where the project will be created.
    relative_path : str
        Path of the file relative to ``base_dir``.
    content : str
        The file's textual content.
    """
    target = base_dir / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    # Remove a possible leading newline for cleanliness
    with open(target, "w", encoding="utf-8") as f:
        f.write(content.lstrip("\n"))


def generate_synthetic_data(csv_path: pathlib.Path, n_samples: int = 10000) -> None:
    """Generate a synthetic classification dataset and write it to a CSV file.

    The dataset consists of eight numeric features (``num_feat_0`` through
    ``num_feat_7``), two categorical features (``cat_feat_0`` and ``cat_feat_1``)
    with values drawn uniformly from ``['A','B','C']`` and ``['D','E','F']``
    respectively, and a binary ``target`` column. Numeric features and targets
    are produced using :func:`~sklearn.datasets.make_classification`.

    Parameters
    ----------
    csv_path : pathlib.Path
        Destination path for the generated CSV file.
    n_samples : int, optional
        Number of samples to generate. Default is 10,000.
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=8,
        n_informative=5,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        random_state=42,
    )
    df = pd.DataFrame(X, columns=[f"num_feat_{i}" for i in range(8)])
    rng = np.random.RandomState(42)
    df["cat_feat_0"] = rng.choice(np.array(["A", "B", "C"]), size=n_samples)
    df["cat_feat_1"] = rng.choice(np.array(["D", "E", "F"]), size=n_samples)
    df["target"] = y
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def create_project_files(base_dir: pathlib.Path) -> None:
    """Create all files required for the project, except for the dataset.

    This function defines a mapping of file paths to their contents and
    iterates over it to write each file. Notebook files are stored as JSON
    strings so that Jupyter can open them directly. After all files are
    written, the directory structure mirrors the original project template.

    Parameters
    ----------
    base_dir : pathlib.Path
        The root of the project directory where files are created.
    """
    files: Dict[str, str] = {
        # Documentation
        "README.md": '''
# Tabular Machine Learning Project Template

This repository provides a production‑grade template for building end‑to‑end machine
learning workflows on tabular data using scikit‑learn and XGBoost. The design is
inspired by Cookiecutter Data Science and modern ML platform architectures: reusable
modules are collected under a ``src`` package, configuration lives in YAML files,
experimentation happens in notebooks, and execution is orchestrated via a command
line interface. The template intentionally keeps deep learning, orchestration
frameworks and web servers out of the core to remain lightweight and focused on
classification and regression problems.

## 🧱 Core Principles

* **Modularity** – All reusable logic resides in ``src/``. Notebooks import
  functions rather than duplicating code.
* **Simplicity** – One command runs the entire pipeline end to end via a CLI.
* **Reproducibility** – Deterministic pipelines driven by configuration, optional MLflow
  logging, and versioned artefacts.
* **Extensibility** – Add new preprocessing steps or models by extending modules and
  updating config files. The API remains stable for consumers.
* **No Bloat** – Supports tabular classification/regression only. Deep learning or
  orchestration layers can be added in the future without polluting core code.
* **Purity & Control** – Functions are pure: they return data structures instead
  of writing files. The orchestrator handles persistence and side effects.

## 📁 Project Structure

```
tabular_ml_project/
├── data/
│   ├── raw/                # Immutable input data (synthetic sample provided)
│   ├── processed/          # Derived intermediate data (not persisted by core)
│   └── external/           # Third‑party data (empty by default)
├── notebooks/             # Exploratory analysis and experimentation
├── src/                   # Reusable Python modules
│   ├── data_ingestion/    # Data loading utilities
│   ├── preprocessing/     # Cleaning & transforms
│   ├── features/          # Feature engineering
│   ├── models/            # Training and prediction
│   ├── evaluation/        # Metrics & visualisations
│   ├── pipelines/         # Pipeline orchestrator and CLI
│   └── utils/             # Config and logging helpers
├── tests/                # Unit and integration tests (pytest)
├── models/               # Versioned trained artefacts (created at runtime)
├── reports/              # Generated HTML/JSON reports (created at runtime)
├── configs/              # YAML configuration files
├── experiments/          # MLflow tracking directory (empty by default)
├── dashboards/           # Streamlit app for MLflow experiment comparison
├── requirements.txt      # Python dependencies
├── pyproject.toml        # Build metadata (minimal)
├── README.md             # This documentation
└── .gitignore
```

## 🚀 Getting Started

1. **Install dependencies** (preferably in a virtual environment):

   ```bash
   pip install -r requirements.txt
   ```

   Note that some optional dependencies (e.g. ``mlflow``, ``streamlit``, ``dtale``) are
   disabled by default to keep the environment lean. Install them as needed:

   ```bash
   pip install mlflow streamlit dtale ydata-profiling
   ```

2. **Explore the data** using the provided notebooks in the ``notebooks/`` directory.
   These notebooks show how to load the sample data, perform simple EDA, and train
   models using the same functions invoked by the CLI.

3. **Run the pipeline via CLI** using the built‑in commands. The CLI is powered
   by [Typer](https://typer.tiangolo.com/); if Typer is not installed, the CLI
   gracefully falls back to a no‑op and you can call the functions programmatically
   instead.

   ```bash
   # Full pipeline: load, preprocess, engineer features, train, evaluate, save
   python -m tabular_ml_project.src.pipelines.pipeline run --config configs/full.yaml

   # Train only (no evaluation or reports)
   python -m tabular_ml_project.src.pipelines.pipeline train --config configs/train.yaml

   # Predict on new data using saved artefacts
   python -m tabular_ml_project.src.pipelines.pipeline predict --config configs/train.yaml --input-path path/to/new_data.csv --output-path predictions.csv

   # Basic EDA (prints info to console)
   python -m tabular_ml_project.src.pipelines.pipeline eda --config configs/base.yaml
   ```

4. **Review reports and artefacts**. After running the pipeline, the following
   outputs are created:

   * ``models/`` – Joblib files for the trained model, preprocessor, feature selector and PCA transformer.
   * ``reports/`` – ``metrics.json`` with evaluation metrics, and HTML files for the
     confusion matrix and feature importance plots.

5. **Visualise experiments** with the optional Streamlit dashboard. Enable MLflow
   logging in your configuration (``mlflow.enabled: true``) and run training. Then start
   the dashboard:

   ```bash
   streamlit run dashboards/app.py
   ```

   Select an experiment and interactively compare runs and metrics.

## 🔁 Configuration

All behaviour is controlled via YAML files in the ``configs/`` directory. The major
sections are:

* ``data`` – Path to the raw input, target column name, test size and random seed.
* ``preprocessing`` – Ordered list of steps: ``impute``, ``encode``, and ``scale``.
* ``features`` – Flags for variance‑based selection and PCA.
* ``model`` – Model type (``rf`` or ``xgb``) and hyperparameters.
* ``output`` – Directories for models and reports, plus the MLflow experiment name.
* ``mlflow`` – Toggle experiment tracking on or off.

Adjust these values to experiment with different pipelines. For example, to add a
new model type, implement a corresponding case in ``src/models/train.py`` and add
appropriate hyperparameters in your YAML.

## 🧪 Testing

The project includes a comprehensive pytest suite under ``tests/``. To run the tests:

```bash
pytest -q
```

Tests cover data ingestion, preprocessing, feature engineering, model training,
and the full pipeline. They are designed to run quickly using the synthetic dataset.

## 🧩 Extensibility Examples

This template is designed to evolve with your needs. Here are some ways to extend it:

* **Add a new model** – Create a new branch in ``src/models/train.py`` keyed off
  ``model_type`` (e.g. ``"svc"`` for Support Vector Classifier). Expose its
  hyperparameters via the YAML config.
* **Introduce a new preprocessing step** – Implement the logic in
  ``src/preprocessing/preprocess.py`` and add the step name to the supported list.
* **Implement additional EDA tools** – Use ``dtale`` or ``ydata-profiling`` in the
  notebooks, or wrap them in functions under ``src/evaluation`` for reuse.
* **Swap in different evaluation metrics** – Modify ``src/evaluation/metrics.py``
  or create new functions to compute domain‑specific metrics.
* **Enable deep learning** – Add a ``dl/`` subpackage under ``src/models`` and
  implement Keras or PyTorch training, keeping the same API style. Document the
  experimental status of this feature in the README.
* **Integrate orchestration** – Adopt Airflow or Prefect by creating DAGs/flows
  that call the CLI entrypoints defined in ``src/pipelines/pipeline.py``.

## 📦 Requirements

The ``requirements.txt`` file lists core dependencies:

* pandas
* numpy
* scikit‑learn
* xgboost
* plotly
* joblib
* pyyaml
* typer (optional for CLI)
* pytest (for testing)

Optional:

* mlflow – experiment tracking
* streamlit – dashboard UI
* dtale, ydata‑profiling – interactive EDA

## ✅ Summary

This project template provides a robust starting point for tabular ML workflows. It
balances simplicity with best practices: a clean project layout, reproducible
configuration, extensible modules, automated tests, and optional experiment
tracking and visualisation. Use it as a foundation for your own classification or
regression projects and build upon it as your requirements grow.
''',
        # YAML configuration files
        "configs/base.yaml": '''
# Base configuration for data loading and minimal preprocessing.
data:
  input_path: data/raw/synthetic.csv
  target: target
  test_size: 0.2
  random_state: 42
preprocessing:
  steps:
    - impute
    - encode
    - scale
features:
  selection: false
  pca: false
model:
  type: rf
  params:
    n_estimators: 50
    max_depth: 5
output:
  model_dir: models
  report_dir: reports
  experiment_name: base_experiment
mlflow:
  enabled: false
''',
        "configs/full.yaml": '''
# Full pipeline configuration. This is the most feature‑complete configuration,
# enabling optional feature selection and PCA, and using XGBoost as the model.
data:
  input_path: data/raw/synthetic.csv
  target: target
  test_size: 0.2
  random_state: 42
preprocessing:
  steps:
    - impute
    - encode
    - scale
features:
  selection: true
  pca: true
  pca_components: 5
model:
  type: xgb
  params:
    n_estimators: 200
    max_depth: 6
    learning_rate: 0.1
output:
  model_dir: models
  report_dir: reports
  experiment_name: full_experiment
mlflow:
  enabled: false
''',
        "configs/train.yaml": '''
# Training-only configuration. This file is similar to ``full.yaml`` but intended
# for the ``train`` CLI command, which runs preprocessing, feature engineering
# and model training without evaluation or report generation.
data:
  input_path: data/raw/synthetic.csv
  target: target
  test_size: 0.2
  random_state: 42
preprocessing:
  steps:
    - impute
    - encode
    - scale
features:
  selection: false
  pca: false
model:
  type: rf
  params:
    n_estimators: 100
    max_depth: 5
output:
  model_dir: models
  report_dir: reports
  experiment_name: training_experiment
mlflow:
  enabled: false
''',
        "configs/test.yaml": '''
# Configuration used within the test suite. Parameters are scaled down to
# minimise runtime and resource usage. Paths are set relative to the project root
# but overridden in tests to use temporary directories for outputs.
data:
  input_path: data/raw/synthetic.csv
  target: target
  test_size: 0.2
  random_state: 42
preprocessing:
  steps:
    - impute
    - encode
    - scale
features:
  selection: false
  pca: false
model:
  type: rf
  params:
    n_estimators: 10
    max_depth: 3
output:
  model_dir: models
  report_dir: reports
  experiment_name: test_experiment
mlflow:
  enabled: false
''',
        # Dashboard
        "dashboards/app.py": '''
"""Streamlit dashboard for comparing MLflow experiments.

This app provides a simple interface for exploring metrics and artefacts logged during
model training runs. It assumes that MLflow has been configured to log runs to the
``experiments/`` directory in the project root. If MLflow is not installed or no
experiments are present, the dashboard displays a helpful message.

To run the dashboard, execute the following command in your terminal:

```
streamlit run dashboards/app.py
```
"""

import pathlib

try:
    import mlflow
    import pandas as pd
    import streamlit as st
    import plotly.express as px
    _available = True
except ImportError:
    _available = False


def main() -> None:
    st = None
    if not _available:
        print(
            "The Streamlit dashboard requires mlflow, streamlit and pandas. Install these"
            " packages to use the dashboard."
        )
        return
    # mypy hints: st is imported above when available
    st.title("MLflow Experiment Dashboard")
    # List available experiments
    experiments = mlflow.search_experiments()
    if not experiments:
        st.warning("No MLflow experiments found. Train models with MLflow enabled to populate runs.")
        return
    exp_names = [exp.name for exp in experiments]
    selected = st.selectbox("Select experiment", exp_names)
    runs = mlflow.search_runs(experiment_names=[selected])
    if runs.empty:
        st.warning(f"No runs found for experiment '{selected}'.")
        return
    metric_columns = [col for col in runs.columns if col.startswith("metrics.")]
    st.subheader("Run Metrics")
    st.dataframe(runs[["run_id"] + metric_columns])
    # Plot first two metrics if available
    if len(metric_columns) >= 2:
        fig = px.scatter(
            runs,
            x=metric_columns[0],
            y=metric_columns[1],
            hover_data=["run_id"],
            title=f"{metric_columns[0]} vs {metric_columns[1]}",
        )
        st.plotly_chart(fig)


if __name__ == "__main__":
    if _available:
        main()
    else:
        print(
            "Required packages for the dashboard are missing. Please install mlflow, streamlit,"
            " pandas, and plotly to run this app."
        )
''',
        # Data ingestion module
        "src/data_ingestion/load_data.py": '''
"""Data loading utilities.

This module provides functions for loading tabular data from various file formats such as
CSV, JSON, and Parquet. Functions are designed to return pandas ``DataFrame`` objects and do
not perform any persistence or side effects. All logic is encapsulated in pure functions
to aid in testing and reuse. Additional file formats can be supported by extending the
``load_data`` function.

Example
-------
>>> from tabular_ml_project.src.data_ingestion.load_data import load_data
>>> df = load_data('data/raw/my_file.csv')
>>> print(df.shape)
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd


def load_data(file_path: Union[str, Path]) -> pd.DataFrame:
    """Load tabular data from a file into a :class:`pandas.DataFrame`.

    Parameters
    ----------
    file_path : Union[str, Path]
        Path to the data file. Supported extensions include ``.csv``, ``.json``, and
        ``.parquet``/``.pq``. JSON files may be either line-delimited (``orient='records'")
        or standard JSON arrays.

    Returns
    -------
    pd.DataFrame
        The loaded data as a DataFrame. Column dtypes are inferred by pandas.

    Raises
    ------
    FileNotFoundError
        If the provided path does not exist.
    ValueError
        If the file extension is not one of the supported types.

    Notes
    -----
    This function does not perform any data cleaning or type coercion. Downstream
    preprocessing modules are responsible for handling missing values, encoding
    categorical variables, and scaling numeric features.
    """
    path = Path(file_path)
    # If a relative path is provided and the file does not exist, attempt to resolve
    # relative to the package root. This allows configuration files to specify
    # dataset paths like ``data/raw/file.csv`` independent of the current working
    # directory.
    if not path.is_absolute():
        candidate = Path(__file__).resolve().parents[2] / path
        if candidate.exists():
            path = candidate
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".json":
        # Try to read JSON lines first; fallback to standard JSON
        try:
            return pd.read_json(path, orient="records", lines=True)
        except ValueError:
            return pd.read_json(path)
    if ext in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(
        f"Unsupported file extension '{ext}'. Only CSV, JSON, and Parquet are supported."
    )
''',
        # Preprocessing module
        "src/preprocessing/preprocess.py": '''
"""Data preprocessing utilities.

This module defines pure functions for cleaning and transforming raw tabular datasets prior
to feature engineering and modelling. The primary entry point is :func:`preprocess`,
which constructs a scikit‑learn ``ColumnTransformer`` based on a list of steps defined in a
configuration. Supported steps include:

* ``impute`` – fill missing values for numeric columns using the median and for
  categorical columns using the most frequent category.
* ``encode`` – one‑hot encode categorical variables using ``OneHotEncoder``.
* ``scale`` – standardise numeric features using ``StandardScaler``.

All transformations are composed into a ``Pipeline`` per feature type and assembled into
a ``ColumnTransformer``. The function returns the transformed ``DataFrame``, the target
Series, and the fitted transformer for later use during inference.

Example
-------
>>> from tabular_ml_project.src.preprocessing.preprocess import preprocess
>>> import pandas as pd
>>> df = pd.DataFrame({'num': [1, 2, None], 'cat': ['a', 'b', 'c'], 'target': [0, 1, 0]})
>>> X, y, transformer = preprocess(df, target='target', steps=['impute', 'encode', 'scale'])
>>> X.head()
"""

from __future__ import annotations

from typing import List, Tuple, Optional, Dict, Any

import pandas as pd

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
except ImportError as exc:  # pragma: no cover - sklearn is a required dependency
    raise ImportError(
        "scikit‑learn is required for preprocessing but is not installed."
    ) from exc


def preprocess(
    df: pd.DataFrame,
    *,
    target: str,
    steps: List[str],
    return_transformer: bool = True,
) -> Tuple[pd.DataFrame, pd.Series, Optional[ColumnTransformer]]:
    """Clean and transform a DataFrame according to a set of preprocessing steps.

    Parameters
    ----------
    df : pd.DataFrame
        Raw input data containing both features and the target column.
    target : str
        Name of the target column. This column is separated from the feature matrix.
    steps : List[str]
        Ordered list of preprocessing steps to apply. Supported values are
        ``'impute'``, ``'encode'``, and ``'scale'``. The order of steps within
        each feature type pipeline follows the order provided.
    return_transformer : bool, default True
        Whether to return the fitted ``ColumnTransformer``. If ``False``, ``None`` is
        returned instead. Returning the transformer allows the same transformations to be
        applied at inference time.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series, Optional[ColumnTransformer]]
        * ``X`` – the transformed feature matrix as a DataFrame with human‑readable
          column names.
        * ``y`` – the target vector.
        * ``transformer`` – the fitted ``ColumnTransformer`` or ``None``.

    Notes
    -----
    The returned feature names follow the convention used by scikit‑learn. Numeric
    column names are preserved after scaling. Categorical column names are expanded into
    multiple one‑hot encoded columns when encoding is enabled.
    """
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in data frame.")
    X = df.drop(columns=[target])
    y = df[target].copy()

    # Identify numeric and categorical columns
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    # Build pipelines for numeric and categorical features
    numeric_pipeline_steps: List[Tuple[str, Any]] = []
    categorical_pipeline_steps: List[Tuple[str, Any]] = []

    for step in steps:
        if step == "impute":
            numeric_pipeline_steps.append(("imputer", SimpleImputer(strategy="median")))
            categorical_pipeline_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
        elif step == "encode":
            # Adjust arguments for OneHotEncoder depending on scikit-learn version. Since
            # version 1.2 the ``sparse`` parameter has been replaced by
            # ``sparse_output``; we inspect the signature to determine which to use.
            encoder_kwargs = {"handle_unknown": "ignore"}
            import inspect
            sig = inspect.signature(OneHotEncoder.__init__)
            if "sparse_output" in sig.parameters:
                encoder_kwargs["sparse_output"] = False
            else:
                encoder_kwargs["sparse"] = False
            categorical_pipeline_steps.append(
                ("encoder", OneHotEncoder(**encoder_kwargs))
            )
        elif step == "scale":
            numeric_pipeline_steps.append(("scaler", StandardScaler()))
        else:
            raise ValueError(f"Unsupported preprocessing step '{step}'.")

    # Assemble pipelines; if no steps defined for a feature type, passthrough
    if numeric_cols:
        numeric_pipeline = Pipeline(numeric_pipeline_steps) if numeric_pipeline_steps else "passthrough"
    else:
        numeric_pipeline = "drop"

    if categorical_cols:
        categorical_pipeline = Pipeline(categorical_pipeline_steps) if categorical_pipeline_steps else "passthrough"
    else:
        categorical_pipeline = "drop"

    transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )

    # Fit and transform
    X_transformed = transformer.fit_transform(X)

    # Derive column names for the transformed DataFrame. New versions of
    # scikit‑learn expose ``get_feature_names_out`` on ColumnTransformer, which
    # simplifies name retrieval. Fall back to manual naming if unavailable.
    if hasattr(transformer, "get_feature_names_out"):
        new_columns = transformer.get_feature_names_out()
    else:
        new_columns: List[str] = []
        # Numeric columns remain unchanged (after scaling) if they are not dropped
        if numeric_cols:
            new_columns.extend(numeric_cols)
        # Handle categorical feature names
        if categorical_cols:
            if any(step == "encode" for step in steps):
                # Attempt to extract names from the encoder
                encoder = None
                if isinstance(categorical_pipeline, Pipeline):
                    encoder = categorical_pipeline.named_steps.get("encoder")
                if encoder is not None and hasattr(encoder, "get_feature_names_out"):
                    encoded_names = encoder.get_feature_names_out(categorical_cols).tolist()
                    new_columns.extend(encoded_names)
                else:
                    new_columns.extend(categorical_cols)
            else:
                new_columns.extend(categorical_cols)

    X_df = pd.DataFrame(X_transformed, columns=new_columns, index=df.index)
    return X_df, y, transformer if return_transformer else None
''',
        # Feature engineering module
        "src/features/build_features.py": '''
"""Feature engineering utilities.

This module encapsulates additional transformations applied after basic preprocessing to
construct higher‑level features. It currently supports simple variance‑based feature
selection and principal component analysis (PCA). These operations are optional and
controlled via configuration.

Example
-------
>>> from tabular_ml_project.src.features.build_features import build_features
>>> import pandas as pd
>>> X = pd.DataFrame({'a': [1, 2, 3], 'b': [0.1, 0.2, 0.3]})
>>> X_new, objs = build_features(X, selection=True, pca=True)
>>> X_new.columns
Index(['pca_0', 'pca_1'], dtype='object')
"""

from __future__ import annotations

from typing import Optional, Tuple, Dict, Any

import pandas as pd

try:
    from sklearn.decomposition import PCA
    from sklearn.feature_selection import VarianceThreshold
except ImportError as exc:  # pragma: no cover - sklearn is required
    raise ImportError(
        "scikit‑learn is required for feature engineering but is not installed."
    ) from exc


def build_features(
    X: pd.DataFrame,
    *,
    selection: bool = False,
    pca: bool = False,
    pca_components: Optional[int] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Perform feature engineering on the preprocessed feature matrix.

    Parameters
    ----------
    X : pd.DataFrame
        Preprocessed feature matrix.
    selection : bool, default False
        Whether to perform variance‑based feature selection using
        :class:`~sklearn.feature_selection.VarianceThreshold`. Low‑variance features
        (zero variance by default) are removed.
    pca : bool, default False
        Whether to perform principal component analysis to reduce dimensionality. If
        ``True``, numeric PCA components will replace the original features.
    pca_components : Optional[int], default None
        Number of principal components to retain. If ``None``, the number of components
        is determined automatically as the minimum of the number of features and 10.
    random_state : int, default 42
        Random seed used when applying PCA for reproducibility.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        * ``X_features`` – the transformed feature matrix.
        * ``objects`` – a dictionary containing fitted objects (e.g. selector, pca_model).

    Notes
    -----
    The returned ``objects`` dictionary can be used to apply the same transformations
    during inference. When no selection or PCA is performed, the dictionary values are
    ``None``.
    """
    objects: Dict[str, Any] = {"selector": None, "pca": None}
    X_current = X.copy()

    # Variance thresholding
    if selection:
        selector = VarianceThreshold()
        X_selected = selector.fit_transform(X_current)
        selected_cols = X_current.columns[selector.get_support()].tolist()
        X_current = pd.DataFrame(X_selected, columns=selected_cols, index=X.index)
        objects["selector"] = selector

    # PCA
    if pca:
        # Determine number of components
        n_components = pca_components or min(10, X_current.shape[1])
        pca_model = PCA(n_components=n_components, random_state=random_state)
        X_pca = pca_model.fit_transform(X_current)
        X_current = pd.DataFrame(
            X_pca,
            columns=[f"pca_{i}" for i in range(X_pca.shape[1])],
            index=X.index,
        )
        objects["pca"] = pca_model

    return X_current, objects
''',
        # Model training module
        "src/models/train.py": '''
"""Model training utilities.

This module defines a unified API for training tabular machine learning models for
classification and regression tasks. Models are specified via a simple string identifier
and a parameter dictionary. Currently supported algorithms include:

* ``rf`` – Random Forest (classification or regression depending on target type)
* ``xgb`` – XGBoost (classification or regression depending on target type)

The function handles optional MLflow logging when the library is available and enabled in
the configuration. If MLflow is not installed or disabled, the training proceeds
normally without experiment tracking.

Example
-------
>>> from tabular_ml_project.src.models.train import train_model
>>> model = train_model(X_train, y_train, model_type='rf', params={'n_estimators': 50})
>>> y_pred = model.predict(X_test)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np

try:
    import mlflow  # type: ignore
    _mlflow_available = True
except ImportError:
    _mlflow_available = False

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.utils.multiclass import type_of_target

try:
    from xgboost import XGBClassifier, XGBRegressor
    _xgboost_available = True
except ImportError:
    _xgboost_available = False


def train_model(
    X: Union[np.ndarray, Any],
    y: Union[np.ndarray, Any],
    *,
    model_type: str,
    params: Optional[Dict[str, Any]] = None,
    mlflow_enabled: bool = False,
    experiment_name: str = "default",
    model_name: Optional[str] = None,
) -> Any:
    """Train a machine learning model.

    Parameters
    ----------
    X : array-like or sparse matrix
        Training feature matrix.
    y : array-like
        Training target vector.
    model_type : str
        Identifier of the model to train. Supported values: ``'rf'`` for Random Forest,
        ``'xgb'`` for XGBoost. Case-insensitive.
    params : dict, optional
        Hyperparameters to pass to the underlying model constructor. If ``None``,
        sensible defaults are used.
    mlflow_enabled : bool, default False
        If ``True`` and MLflow is installed, the training run will be logged to MLflow
        using autologging.
    experiment_name : str, default "default"
        Name of the MLflow experiment. Ignored if MLflow is not enabled.
    model_name : str, optional
        Optional name for the model when logging to MLflow. If not provided, the
        ``model_type`` value is used.

    Returns
    -------
    Any
        Trained model instance. The exact type depends on ``model_type``.

    Raises
    ------
    ValueError
        If an unsupported model type is supplied or required dependencies are missing.
    """
    params = params or {}
    model_type = model_type.lower()
    target_type = type_of_target(y)
    is_classification = target_type in {"binary", "multiclass"}

    # Instantiate the appropriate model
    if model_type == "rf":
        if is_classification:
            model = RandomForestClassifier(**params)
        else:
            model = RandomForestRegressor(**params)
    elif model_type == "xgb":
        if not _xgboost_available:
            raise ValueError(
                "XGBoost is not available in this environment. Please install xgboost or choose a different model type."
            )
        if is_classification:
            model = XGBClassifier(use_label_encoder=False, eval_metric="logloss", **params)
        else:
            model = XGBRegressor(**params)
    else:
        raise ValueError(f"Unsupported model type '{model_type}'.")

    # Optionally log via MLflow
    if mlflow_enabled and _mlflow_available:
        mlflow.set_experiment(experiment_name)
        run_name = model_name or model_type
        with mlflow.start_run(run_name=run_name):
            try:
                from mlflow import sklearn as mlflow_sklearn  # type: ignore
            except Exception:
                mlflow_sklearn = None
            # enable autologging if available
            if hasattr(mlflow, "autolog"):
                mlflow.autolog()
            model.fit(X, y)
            return model

    # Train without MLflow
    model.fit(X, y)
    return model
''',
        # Prediction module
        "src/models/predict.py": '''
"""Prediction utilities.

This module provides functions for generating predictions from trained models. The
functions are intentionally minimal: they accept a model and a feature matrix and return
the raw predictions or class probabilities. Keeping the prediction logic separate makes
it easier to unit test and to swap in alternative models without modifying the rest of
the codebase.
"""

from __future__ import annotations

from typing import Any, Union, Optional

import numpy as np


def predict(model: Any, X: Union[np.ndarray, Any]) -> np.ndarray:
    """Generate point predictions from a trained model.

    Parameters
    ----------
    model : Any
        A fitted estimator that implements a ``predict`` method.
    X : array-like or sparse matrix
        Feature matrix for which to generate predictions.

    Returns
    -------
    np.ndarray
        Predicted labels or continuous values, depending on the model type.
    """
    return model.predict(X)


def predict_proba(model: Any, X: Union[np.ndarray, Any]) -> Optional[np.ndarray]:
    """Generate class probability estimates if supported by the model.

    Parameters
    ----------
    model : Any
        A fitted classifier that implements a ``predict_proba`` method.
    X : array-like or sparse matrix
        Feature matrix for which to generate probability estimates.

    Returns
    -------
    Optional[np.ndarray]
        Predicted class probabilities, or ``None`` if the model does not support
        probability estimates.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return None
''',
        # Evaluation module
        "src/evaluation/metrics.py": '''
"""Evaluation utilities for classification and regression models.

This module encapsulates common metrics and visualisations used to assess model
performance. For classification tasks, accuracy, precision, recall, and ROC AUC are
computed. For regression tasks, mean squared error (MSE), mean absolute error (MAE),
and R-squared are available. Plotly is used to generate interactive confusion matrix
and feature importance charts, which can be saved by the pipeline orchestrator.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Any

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        roc_auc_score,
        mean_squared_error,
        mean_absolute_error,
        r2_score,
        confusion_matrix,
    )
except ImportError as exc:  # pragma: no cover - sklearn is required
    raise ImportError(
        "scikit‑learn is required for evaluation but is not installed."
    ) from exc

try:
    import plotly.graph_objects as go
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Plotly is required for visualisations but is not installed."
    ) from exc


def classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    y_prob: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Compute a suite of common classification metrics.

    Parameters
    ----------
    y_true : sequence of shape (n_samples,)
        True labels.
    y_pred : sequence of shape (n_samples,)
        Predicted labels.
    y_prob : sequence of shape (n_samples,), optional
        Predicted probabilities for the positive class. If provided, ROC AUC is
        computed; otherwise it is omitted.

    Returns
    -------
    Dict[str, float]
        Dictionary containing accuracy, precision, recall, and optionally ROC AUC.
    """
    metrics: Dict[str, float] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            # If only one class present in y_true, ROC AUC is undefined
            metrics["roc_auc"] = float("nan")
    return metrics


def regression_metrics(y_true: Sequence[Any], y_pred: Sequence[Any]) -> Dict[str, float]:
    """Compute a suite of common regression metrics.

    Parameters
    ----------
    y_true : sequence of shape (n_samples,)
        True target values.
    y_pred : sequence of shape (n_samples,)
        Predicted target values.

    Returns
    -------
    Dict[str, float]
        Dictionary containing mean squared error, mean absolute error, and R-squared.
    """
    return {
        "mse": mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def confusion_matrix_plot(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    labels: Optional[Sequence[Any]] = None,
    title: str = "Confusion Matrix",
) -> go.Figure:
    """Generate a Plotly heatmap representing the confusion matrix.

    Parameters
    ----------
    y_true : sequence of shape (n_samples,)
        True labels.
    y_pred : sequence of shape (n_samples,)
        Predicted labels.
    labels : sequence, optional
        Names of the classes. If ``None``, unique values from ``y_true`` are used.
    title : str, default "Confusion Matrix"
        Title for the heatmap.

    Returns
    -------
    go.Figure
        Plotly figure object representing the confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    labels_list = list(labels) if labels is not None else np.unique(y_true)
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels_list,
            y=labels_list,
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted label",
        yaxis_title="True label",
    )
    return fig


def feature_importance_plot(
    model: Any,
    feature_names: Sequence[str],
    *,
    title: str = "Feature Importance",
    max_features: int = 20,
) -> Optional[go.Figure]:
    """Create a bar chart of feature importances if available on the model.

    Parameters
    ----------
    model : Any
        A fitted model with either a ``feature_importances_`` attribute (e.g., tree‑based
        models) or a ``get_booster().get_score()`` method for XGBoost.
    feature_names : sequence of str
        Names of the input features corresponding to the order used during training.
    title : str, default "Feature Importance"
        Title for the bar chart.
    max_features : int, default 20
        Maximum number of features to display. If fewer features are available, all
        are shown.

    Returns
    -------
    Optional[go.Figure]
        Plotly bar chart of feature importances, or ``None`` if importances are not
        available on the model.
    """
    importances: Optional[Dict[str, float]] = None
    if hasattr(model, "feature_importances_"):
        importances = dict(zip(feature_names, model.feature_importances_))
    else:
        # Attempt to extract importance from XGBoost booster
        booster = getattr(model, "get_booster", None)
        if booster is not None:
            # importance values keyed by feature index like 'f0', 'f1', ...
            score = booster().get_score(importance_type="gain")  # type: ignore
            importances = {
                feature_names[int(k[1:])]: v for k, v in score.items() if k.startswith("f")
            }
    if not importances:
        return None
    # Sort importances and truncate
    sorted_items = sorted(importances.items(), key=lambda item: item[1], reverse=True)
    sorted_items = sorted_items[:max_features]
    feat_names, feat_scores = zip(*sorted_items)
    fig = go.Figure(
        data=go.Bar(x=feat_scores, y=feat_names, orientation="h"),
    )
    fig.update_layout(
        title=title,
        xaxis_title="Importance",
        yaxis_title="Feature",
        yaxis=dict(autorange="reversed"),
    )
    return fig
''',
        # Pipeline orchestrator
        "src/pipelines/pipeline.py": '''
"""Pipeline orchestrator for tabular machine learning workflows.

This module glues together the individual pieces of the project—data loading,
preprocessing, feature engineering, model training, evaluation, and persistence—into a
cohesive pipeline. Users typically interact with the pipeline via the provided CLI
commands, but the core functions can also be imported and called directly for use in
tests or other scripts.

The pipeline is intentionally deterministic: it reads input data from the path
specified in the configuration file, applies pure transformation functions, and saves
outputs to the locations defined in the same configuration. No hidden side effects occur
inside the lower‑level modules. Optional MLflow integration logs experiments when
configured and available.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import typer
    _typer_available = True
except ImportError:
    # If Typer is not available, CLI features will be disabled. The pipeline functions
    # can still be imported and executed programmatically.
    _typer_available = False

from sklearn.model_selection import train_test_split
from joblib import dump, load

from ..utils.config import load_config
from ..utils.logger import get_logger
from ..data_ingestion.load_data import load_data
from ..preprocessing.preprocess import preprocess
from ..features.build_features import build_features
from ..models.train import train_model
from ..models.predict import predict, predict_proba
from ..evaluation.metrics import (
    classification_metrics,
    regression_metrics,
    confusion_matrix_plot,
    feature_importance_plot,
)


def _ensure_dir(path: Path) -> None:
    """Create a directory if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)


def run_pipeline(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute the full pipeline using a loaded configuration dictionary.

    Parameters
    ----------
    config : dict
        Parsed YAML configuration specifying data paths, preprocessing steps, model
        parameters, and output locations.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing evaluation metrics. Additional artefacts are saved to
        disk as specified in the configuration.
    """
    logger = get_logger(__name__)
    logger.info("Starting full pipeline execution")

    # Load data
    data_cfg = config.get("data", {})
    df = load_data(data_cfg["input_path"])
    target_col = data_cfg["target"]

    # Preprocess
    preprocess_cfg = config.get("preprocessing", {})
    steps = preprocess_cfg.get("steps", [])
    X_pre, y, transformer = preprocess(df, target=target_col, steps=steps)

    # Feature engineering
    feat_cfg = config.get("features", {})
    selection = bool(feat_cfg.get("selection", False))
    pca = bool(feat_cfg.get("pca", False))
    pca_components = feat_cfg.get("pca_components")
    X_feat, feat_objects = build_features(
        X_pre,
        selection=selection,
        pca=pca,
        pca_components=pca_components,
    )

    # Split into train and test
    test_size = data_cfg.get("test_size", 0.2)
    random_state = data_cfg.get("random_state", 42)
    stratify = y if len(set(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_feat,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    # Train model
    model_cfg = config.get("model", {})
    model_type = model_cfg.get("type", "rf")
    model_params = model_cfg.get("params", {})
    mlflow_cfg = config.get("mlflow", {})
    mlflow_enabled = bool(mlflow_cfg.get("enabled", False))
    experiment_name = config.get("output", {}).get("experiment_name", "default")
    model = train_model(
        X_train,
        y_train,
        model_type=model_type,
        params=model_params,
        mlflow_enabled=mlflow_enabled,
        experiment_name=experiment_name,
    )

    # Evaluate
    y_pred = predict(model, X_test)
    y_prob = None
    if hasattr(model, "predict_proba"):
        prob = predict_proba(model, X_test)
        if prob is not None:
            # For binary classification, take probability of positive class
            y_prob = prob[:, 1] if prob.ndim == 2 and prob.shape[1] > 1 else prob

    # Determine regression vs classification
    metrics: Dict[str, Any]
    if len(set(y)) > 2 or (y.dtype.kind in {"i", "u"} and len(set(y)) > 2):
        # Multi-class or multi-label classification. Use classification metrics anyway.
        metrics = classification_metrics(y_test, y_pred, y_prob=y_prob)
    else:
        metrics = classification_metrics(y_test, y_pred, y_prob=y_prob)

    logger.info("Evaluation metrics computed: %s", metrics)

    # Generate plots
    cm_fig = confusion_matrix_plot(y_test, y_pred, title="Confusion Matrix")
    fi_fig = feature_importance_plot(model, X_feat.columns, title="Feature Importance")

    # Save outputs
    output_cfg = config.get("output", {})
    model_dir = Path(output_cfg.get("model_dir", "models"))
    report_dir = Path(output_cfg.get("report_dir", "reports"))
    _ensure_dir(model_dir)
    _ensure_dir(report_dir)

    # Persist model and preprocessing artefacts
    model_path = model_dir / f"{model_type}_model.joblib"
    dump(model, model_path)
    if transformer is not None:
        dump(transformer, model_dir / "preprocessor.joblib")
    if feat_objects.get("selector") is not None:
        dump(feat_objects["selector"], model_dir / "feature_selector.joblib")
    if feat_objects.get("pca") is not None:
        dump(feat_objects["pca"], model_dir / "pca.joblib")

    # Save metrics to a JSON file for easy ingestion
    import json
    metrics_path = report_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save plots as HTML
    cm_path = report_dir / "confusion_matrix.html"
    fi_path = report_dir / "feature_importance.html"
    cm_fig.write_html(str(cm_path))
    if fi_fig is not None:
        fi_fig.write_html(str(fi_path))

    logger.info("Pipeline execution completed successfully")
    return metrics


def train_pipeline(config: Dict[str, Any]) -> Any:
    """Train a model and persist artefacts without evaluation or reporting.

    This function is useful for scenarios where training and inference are decoupled,
    such as production model updates. It shares much of the logic with
    :func:`run_pipeline` but omits test splitting and evaluation.

    Parameters
    ----------
    config : dict
        Configuration dictionary.

    Returns
    -------
    Any
        Trained model instance.
    """
    logger = get_logger(__name__)
    logger.info("Starting training pipeline")
    df = load_data(config["data"]["input_path"])
    X_pre, y, transformer = preprocess(
        df,
        target=config["data"]["target"],
        steps=config.get("preprocessing", {}).get("steps", []),
    )
    X_feat, feat_objects = build_features(
        X_pre,
        selection=config.get("features", {}).get("selection", False),
        pca=config.get("features", {}).get("pca", False),
        pca_components=config.get("features", {}).get("pca_components"),
    )
    model = train_model(
        X_feat,
        y,
        model_type=config["model"]["type"],
        params=config["model"].get("params"),
        mlflow_enabled=config.get("mlflow", {}).get("enabled", False),
        experiment_name=config.get("output", {}).get("experiment_name", "default"),
    )
    # Persist artefacts
    model_dir = Path(config.get("output", {}).get("model_dir", "models"))
    _ensure_dir(model_dir)
    dump(model, model_dir / f"{config['model']['type']}_model.joblib")
    if transformer is not None:
        dump(transformer, model_dir / "preprocessor.joblib")
    if feat_objects.get("selector") is not None:
        dump(feat_objects["selector"], model_dir / "feature_selector.joblib")
    if feat_objects.get("pca") is not None:
        dump(feat_objects["pca"], model_dir / "pca.joblib")
    logger.info("Training pipeline completed")
    return model


def predict_pipeline(config: Dict[str, Any], input_path: str, output_path: Optional[str] = None) -> pd.DataFrame:
    """Generate predictions for new data using previously trained artefacts.

    Parameters
    ----------
    config : dict
        Configuration dictionary used during training. This is expected to contain
        paths to the saved model and transformers.
    input_path : str
        Path to the file containing data to predict on.
    output_path : str, optional
        If provided, predictions are written to this CSV file. Otherwise, the
        predictions are returned as a DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame containing predictions. A ``prediction`` column is added to the
        original features.
    """
    import pandas as pd
    logger = get_logger(__name__)
    logger.info("Starting prediction pipeline")
    df = load_data(input_path)
    model_dir = Path(config.get("output", {}).get("model_dir", "models"))
    model_path = model_dir / f"{config['model']['type']}_model.joblib"
    # Load artefacts
    model = load(model_path)
    transformer_path = model_dir / "preprocessor.joblib"
    transformer = load(transformer_path) if transformer_path.exists() else None
    selector_path = model_dir / "feature_selector.joblib"
    selector = load(selector_path) if selector_path.exists() else None
    pca_path = model_dir / "pca.joblib"
    pca_model = load(pca_path) if pca_path.exists() else None
    # Preprocess new data
    X_pre, _, _ = preprocess(
        df,
        target=config["data"]["target"],
        steps=config.get("preprocessing", {}).get("steps", []),
    )
    # Apply feature selection/PCA if present
    if selector is not None:
        X_pre = pd.DataFrame(
            selector.transform(X_pre),
            columns=X_pre.columns[selector.get_support()],
            index=X_pre.index,
        )
    if pca_model is not None:
        X_pre = pd.DataFrame(
            pca_model.transform(X_pre),
            columns=[f"pca_{i}" for i in range(pca_model.n_components_)],
            index=X_pre.index,
        )
    # Predict
    preds = predict(model, X_pre)
    result = df.copy()
    result["prediction"] = preds
    if output_path:
        out_path = Path(output_path)
        _ensure_dir(out_path.parent)
        result.to_csv(out_path, index=False)
        logger.info("Predictions saved to %s", out_path)
    logger.info("Prediction pipeline completed")
    return result


def eda_pipeline(config: Dict[str, Any]) -> None:
    """Perform exploratory data analysis on the raw data.

    This function is intentionally minimal. It loads the data and prints basic
    information to the log. Users are encouraged to perform more comprehensive EDA in
    the provided notebooks using tools such as dtale or ydata-profiling.

    Parameters
    ----------
    config : dict
        Configuration dictionary.
    """
    logger = get_logger(__name__)
    df = load_data(config["data"]["input_path"])
    logger.info("Data shape: %s", df.shape)
    logger.info("Data types:\n%s", df.dtypes)
    logger.info("Missing values:\n%s", df.isna().sum())


# CLI definitions
if _typer_available:
    app = typer.Typer(help="Command line interface for the tabular ML pipeline.")

    @app.command()
    def run(config: str = typer.Option(..., help="Path to configuration YAML file.")) -> None:
        """Run the full pipeline: preprocess, feature engineer, train, evaluate, and save."""
        cfg = load_config(config)
        run_pipeline(cfg)

    @app.command()
    def train(config: str = typer.Option(..., help="Path to configuration YAML file.")) -> None:
        """Train a model and save artefacts without evaluation."""
        cfg = load_config(config)
        train_pipeline(cfg)

    @app.command()
    def predict(
        config: str = typer.Option(..., help="Path to configuration YAML file used during training."),
        input_path: str = typer.Option(..., help="Path to new data for prediction."),
        output_path: Optional[str] = typer.Option(None, help="Optional path to save predictions as CSV."),
    ) -> None:
        """Generate predictions for new data using trained artefacts."""
        cfg = load_config(config)
        predict_pipeline(cfg, input_path=input_path, output_path=output_path)

    @app.command()
    def eda(config: str = typer.Option(..., help="Path to configuration YAML file.")) -> None:
        """Perform a lightweight EDA on the raw data."""
        cfg = load_config(config)
        eda_pipeline(cfg)

    def _entrypoint():  # pragma: no cover
        app()

else:
    def _entrypoint() -> None:  # pragma: no cover
        """Fallback entrypoint when Typer is unavailable. Prints a helpful message."""
        print(
            "Typer is not installed. CLI commands are unavailable.\n"
            "You can still run the pipeline programmatically by importing \n"
            "tabular_ml_project.src.pipelines.pipeline and calling run_pipeline()."
        )


if __name__ == "__main__":  # pragma: no cover
    _entrypoint()
''',
        # Utils modules
        "src/utils/config.py": '''
"""Configuration loading utilities.

The pipeline is driven entirely by YAML configuration files stored in the ``configs/``
directory. This module provides helper functions to read those files into native Python
structures. Separating configuration from code promotes reproducibility and makes it
straightforward to add new models or preprocessing steps without modifying the source.

Example
-------
>>> from tabular_ml_project.src.utils.config import load_config
>>> cfg = load_config('configs/train.yaml')
>>> print(cfg['model'])
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import yaml


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Parameters
    ----------
    config_path : Union[str, Path]
        Path to a YAML configuration file. Relative paths are resolved relative to the
        project root when this package is installed, but absolute paths are also
        accepted.

    Returns
    -------
    Dict[str, Any]
        Parsed configuration as a dictionary.

    Raises
    ------
    FileNotFoundError
        If the specified file does not exist.
    yaml.YAMLError
        If the file contains invalid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
''',
        "src/utils/logger.py": '''
"""Logging utilities.

This module centralises the configuration of application‑wide logging. By using
:func:`get_logger` to obtain loggers throughout the codebase, all messages will share
a consistent format and verbosity level. The logger is configured once on first use
and subsequent calls return the same logger instance.
"""

from __future__ import annotations

import logging


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger with the specified name.

    Parameters
    ----------
    name : str
        Name of the logger (typically ``__name__`` of the calling module).
    level : int, default ``logging.INFO``
        Minimum log level. Messages below this level will be ignored.

    Returns
    -------
    logging.Logger
        Configured logger instance.

    Notes
    -----
    If the logger has not previously been configured, a new handler is attached
    that outputs to standard output with a simple message format. Subsequent calls
    return the same logger instance without adding additional handlers.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        # Configure the logger only once
        logger.setLevel(level)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="[%(asctime)s] %(levelname)s - %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
''',
        # Tests
        "tests/test_data_ingestion.py": '''
"""Tests for the data ingestion module."""

from pathlib import Path

from tabular_ml_project.src.data_ingestion.load_data import load_data


def test_load_data_csv() -> None:
    """Ensure the loader reads CSV files into a DataFrame."""
    # Locate the synthetic dataset relative to the project root
    data_path = Path(__file__).resolve().parents[2] / "data" / "raw" / "synthetic.csv"
    df = load_data(data_path)
    assert not df.empty
    # Check for expected columns
    assert "target" in df.columns
    # Confirm there are numeric and categorical features
    numeric_cols = df.select_dtypes(include=["number"]).columns
    categorical_cols = df.select_dtypes(include=["object"]).columns
    assert len(numeric_cols) > 0
    assert len(categorical_cols) > 0
''',
        "tests/test_preprocessing.py": '''
"""Tests for the preprocessing module."""

from pathlib import Path

from tabular_ml_project.src.data_ingestion.load_data import load_data
from tabular_ml_project.src.preprocessing.preprocess import preprocess


def test_preprocess_steps() -> None:
    """Verify that preprocessing produces a DataFrame without missing values and
    with expanded categorical features when encoding is enabled."""
    data_path = Path(__file__).resolve().parents[2] / "data" / "raw" / "synthetic.csv"
    df = load_data(data_path)
    X_pre, y, transformer = preprocess(df, target="target", steps=["impute", "encode", "scale"])
    # Ensure no missing values remain after imputation
    assert X_pre.isnull().sum().sum() == 0
    # The number of rows must match the original
    assert len(X_pre) == len(df)
    # Confirm that categorical variables have been one‑hot encoded (i.e., no object dtype)
    assert not any(X_pre.dtypes == object)
    # Transformer should be returned
    assert transformer is not None
''',
        "tests/test_features.py": '''
"""Tests for the feature engineering module."""

from pathlib import Path

from tabular_ml_project.src.data_ingestion.load_data import load_data
from tabular_ml_project.src.preprocessing.preprocess import preprocess
from tabular_ml_project.src.features.build_features import build_features


def test_feature_engineering() -> None:
    """Ensure that feature selection and PCA reduce the number of features as expected."""
    data_path = Path(__file__).resolve().parents[2] / "data" / "raw" / "synthetic.csv"
    df = load_data(data_path)
    X_pre, y, _ = preprocess(df, target="target", steps=["impute", "encode", "scale"])
    # Without selection or PCA, feature count remains unchanged
    X_no, objs_no = build_features(X_pre, selection=False, pca=False)
    assert X_no.shape[1] == X_pre.shape[1]
    # With selection and PCA, feature count should be reduced
    X_sel_pca, objs = build_features(X_pre, selection=True, pca=True, pca_components=3)
    assert X_sel_pca.shape[1] == 3
    # Ensure objects contain fitted models
    assert objs["selector"] is not None
    assert objs["pca"] is not None
''',
        "tests/test_models.py": '''
"""Tests for the model training and prediction modules."""

from pathlib import Path

from tabular_ml_project.src.data_ingestion.load_data import load_data
from tabular_ml_project.src.preprocessing.preprocess import preprocess
from tabular_ml_project.src.features.build_features import build_features
from tabular_ml_project.src.models.train import train_model
from tabular_ml_project.src.models.predict import predict, predict_proba


def test_train_and_predict_rf() -> None:
    """Train a Random Forest and ensure predictions are generated."""
    data_path = Path(__file__).resolve().parents[2] / "data" / "raw" / "synthetic.csv"
    df = load_data(data_path)
    X_pre, y, _ = preprocess(df, target="target", steps=["impute", "encode", "scale"])
    X_feat, _ = build_features(X_pre, selection=False, pca=False)
    model = train_model(X_feat, y, model_type="rf", params={"n_estimators": 10, "max_depth": 3})
    preds = predict(model, X_feat)
    assert len(preds) == len(X_feat)
    prob = predict_proba(model, X_feat)
    # Some RF configurations may not have predict_proba (regression), so check conditionally
    if prob is not None:
        assert prob.shape[0] == len(X_feat)
''',
        "tests/test_pipeline.py": '''
"""Integration tests for the full pipeline."""

from pathlib import Path
import json

import pytest

from tabular_ml_project.src.utils.config import load_config
from tabular_ml_project.src.pipelines.pipeline import run_pipeline


@pytest.fixture
def test_config(tmp_path) -> dict:
    """Load the test configuration and override output directories with a temporary path."""
    # Path to the test YAML config relative to the repo root
    config_path = Path(__file__).resolve().parents[2] / "configs" / "test.yaml"
    cfg = load_config(config_path)
    # Override output directories to temporary ones
    cfg["output"]["model_dir"] = str(tmp_path / "models")
    cfg["output"]["report_dir"] = str(tmp_path / "reports")
    return cfg


def test_run_pipeline_returns_metrics(test_config, tmp_path) -> None:
    """Run the full pipeline on the synthetic dataset and verify outputs."""
    metrics = run_pipeline(test_config)
    # Ensure essential metrics exist
    assert "accuracy" in metrics
    # Confirm that model artefacts were created
    model_path = Path(test_config["output"]["model_dir"]) / f"{test_config['model']['type']}_model.joblib"
    assert model_path.exists()
    # Confirm that metrics file was written
    report_dir = Path(test_config["output"]["report_dir"])
    metrics_file = report_dir / "metrics.json"
    assert metrics_file.exists()
    loaded_metrics = json.loads(metrics_file.read_text())
    assert isinstance(loaded_metrics, dict)
''',
        # Notebooks as JSON strings
        "notebooks/01_data_ingestion.ipynb": '''
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Data Ingestion\n",
    "\n",
    "This notebook demonstrates loading the raw synthetic dataset using the reusable functions in the ``src`` package. By isolating IO logic in the package, notebooks remain thin and focused on exploration rather than reinventing loading routines."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from tabular_ml_project.src.data_ingestion.load_data import load_data\n",
    "\n",
    "# Load the synthetic CSV file\n",
    "df = load_data('data/raw/synthetic.csv')\n",
    "# Display basic information\n",
    "df.head()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "pygments_lexer": "ipython3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
''',
        "notebooks/02_eda.ipynb": '''
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Exploratory Data Analysis\n",
    "\n",
    "Use this notebook to explore the synthetic dataset. The heavy lifting (profiling, plotting) should be done with libraries like `dtale` or `ydata_profiling`. Here we compute a few simple statistics as a starting point."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from tabular_ml_project.src.data_ingestion.load_data import load_data\n",
    "import pandas as pd\n",
    "\n",
    "# Load data\n",
    "df = load_data('data/raw/synthetic.csv')\n",
    "\n",
    "# Show summary statistics\n",
    "df.describe(include='all')"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "pygments_lexer": "ipython3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
''',
        "notebooks/03_experimentation.ipynb": '''
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Model Experimentation\n",
    "\n",
    "In this notebook you can experiment with different models and hyperparameters using the functions defined in the ``src`` package. The goal is to keep experimentation reproducible and easily transferrable to the command‑line pipeline."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from tabular_ml_project.src.data_ingestion.load_data import load_data\n",
    "from tabular_ml_project.src.preprocessing.preprocess import preprocess\n",
    "from tabular_ml_project.src.features.build_features import build_features\n",
    "from tabular_ml_project.src.models.train import train_model\n",
    "from tabular_ml_project.src.models.predict import predict_proba, predict\n",
    "from tabular_ml_project.src.evaluation.metrics import classification_metrics\n",
    "from sklearn.model_selection import train_test_split\n",
    "\n",
    "# Load and preprocess data\n",
    "df = load_data('data/raw/synthetic.csv')\n",
    "X_pre, y, _ = preprocess(df, target='target', steps=['impute', 'encode', 'scale'])\n",
    "X_feat, _ = build_features(X_pre, selection=False, pca=False)\n",
    "\n",
    "# Split\n",
    "X_train, X_test, y_train, y_test = train_test_split(X_feat, y, test_size=0.2, random_state=42)\n",
    "\n",
    "# Train a Random Forest with custom hyperparameters\n",
    "model = train_model(X_train, y_train, model_type='rf', params={'n_estimators': 50, 'max_depth': 5})\n",
    "\n",
    "# Evaluate\n",
    "y_pred = predict(model, X_test)\n",
    "y_prob = predict_proba(model, X_test)\n",
    "\n",
    "metrics = classification_metrics(y_test, y_pred, y_prob=y_prob[:,1] if y_prob is not None else None)\n",
    "metrics"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "pygments_lexer": "ipython3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
''',
        # Build metadata and requirements
        "pyproject.toml": '''
[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "tabular_ml_project"
version = "0.1.0"
description = "A modular template for tabular ML workflows"
readme = "README.md"
requires-python = ">=3.8"
authors = [
    {name = "Your Name", email = "you@example.com"}
]
dependencies = [
    "pandas",
    "numpy",
    "scikit-learn",
    "xgboost",
    "plotly",
    "joblib",
    "pyyaml",
    "typer>=0.6,<0.10"
]

[project.optional-dependencies]
mlflow = ["mlflow"]
dashboard = ["streamlit"]
eda = ["dtale", "ydata-profiling"]
dev = ["pytest"]
''',
        "requirements.txt": '''
pandas
numpy
scikit-learn
xgboost
plotly
joblib
pyyaml
typer>=0.6,<0.10
pytest
mlflow; extra == "mlflow"
streamlit; extra == "dashboard"
dtale; extra == "eda"
ydata-profiling; extra == "eda"
''',
        ".gitignore": '''
# Byte-compiled / optimized / DLL files
__pycache__/
*.py[cod]
*$py.class

# C extensions
*.so

# Distribution / packaging
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual environments
.env/
.venv/
env/
venv/
ENV/
env.bak/
venv.bak/

# PyInstaller
#  Usually these files are written by a python script from a template
#  before PyInstaller builds the exe, so as to inject date/other infos into it.
*.manifest
*.spec

# Installer logs
pip-log.txt
pip-delete-this-directory.txt

# Unit test / coverage reports
htmlcov/
.tox/
.nox/
.coverage
.coverage.*
.cache
nosetests.xml
coverage.xml
*.cover
*.py,cover
.hypothesis/
.pytest_cache/

# Jupyter Notebook checkpoints
**/.ipynb_checkpoints

# Notebook metadata and outputs
*.nbconvert.ipynb

# Pyre type checker
.pyre/

# mypy type checker
.mypy_cache/

# Sphinx documentation
docs/_build/

# MLflow experiments
experiments/

# Model artefacts
models/

# Reports
reports/
'''
    }
    # Write each file to disk
    for rel_path, content in files.items():
        write_file(base_dir, rel_path, content)


def main() -> None:
    """Entry point for the setup script.

    Creates the ``tabular_ml_project`` directory, writes all static files,
    generates the synthetic dataset, and prepares empty directories for outputs.
    """
    script_dir = pathlib.Path(__file__).resolve().parent
    project_root = script_dir / "tabular_ml_project"
    # Create or clear the project directory
    project_root.mkdir(parents=True, exist_ok=True)
    # Populate the directory with source, configs, tests, etc.
    create_project_files(project_root)
    # Generate synthetic dataset
    data_csv = project_root / "data" / "raw" / "synthetic.csv"
    generate_synthetic_data(data_csv)
    # Ensure these directories exist for the pipeline to write outputs
    for sub in ["data/processed", "data/external", "experiments", "models", "reports"]:
        (project_root / sub).mkdir(parents=True, exist_ok=True)
    print(f"Created tabular_ml_project at {project_root.resolve()}")


if __name__ == "__main__":
    main()