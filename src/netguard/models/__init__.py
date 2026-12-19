import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits


def log_transform(x: pd.DataFrame) -> np.ndarray:
    return np.log1p(x.clip(lower=0))


def fit(x: pd.DataFrame, y: pd.Series, cfg: dict) -> dict[str, Pipeline]:
    options = {"random_state": cfg["seed"], "class_weight": "balanced"}
    models = {
        "logistic": make_pipeline(
            FunctionTransformer(log_transform),
            StandardScaler(),
            LogisticRegression(max_iter=500, **options),
        ),
        "forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=cfg["trees"],
                max_depth=cfg["depth"],
                min_samples_leaf=5,
                n_jobs=cfg["jobs"],
                **options,
            )
        ),
    }
    with threadpool_limits(limits=1, user_api="blas"):
        for model in models.values():
            model.fit(x, y)
    return models


def boosted(x: pd.DataFrame, y: pd.Series, cfg: dict) -> Pipeline:
    from lightgbm import LGBMClassifier

    model = make_pipeline(
        LGBMClassifier(
            random_state=cfg["seed"],
            class_weight="balanced",
            n_jobs=cfg["jobs"],
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
    )
    return model.fit(x, y)
