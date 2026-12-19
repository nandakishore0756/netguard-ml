from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.pipeline import Pipeline


def score(
    model: Pipeline,
    x: pd.DataFrame,
    y: pd.Series,
    goal: float,
    out: Path,
    cutoff: float | None = None,
    families: pd.Series | None = None,
) -> dict:
    start = perf_counter()
    p = model.predict_proba(x)[:, 1]
    latency = (perf_counter() - start) * 1e6 / len(x)
    pred = p >= (0.5 if cutoff is None else cutoff)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    result = {
        "classes": classification_report(
            y,
            pred,
            labels=[0, 1],
            target_names=["benign", "attack"],
            output_dict=True,
            zero_division=0,
        ),
        "matrix": cm.tolist(),
        "batch_us_per_flow": latency,
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay(cm, display_labels=["benign", "attack"]).plot(
        ax=axes[0], colorbar=False
    )
    if y.nunique() == 2:
        precision, recall, _ = precision_recall_curve(y, p)
        if cutoff is None:
            fpr, tpr, threshold = roc_curve(y, p, drop_intermediate=False)
            i = np.flatnonzero(tpr >= goal)[0]
            result.update(
                pr_auc=float(auc(recall, precision)),
                fpr=float(fpr[i]),
                achieved_recall=float(tpr[i]),
                threshold=float(threshold[i]),
            )
        else:
            result.update(
                pr_auc=float(auc(recall, precision)),
                threshold=cutoff,
                fpr=float(cm[0, 1] / cm[0].sum()),
            )
        if families is not None:
            result["family_recall"] = {
                str(k): {"support": len(g), "recall": float(g.mean())}
                for k, g in pd.Series(pred, index=y.index).groupby(
                    families, observed=True
                )
                if k != "BENIGN"
            }
        axes[1].plot(recall, precision)
        axes[1].set(xlabel="Recall", ylabel="Attack precision", ylim=(0, 1.02))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return result


def importance(
    model: Pipeline, train: pd.DataFrame, test: pd.DataFrame, seed: int, out: Path
) -> dict:
    import shap

    # Permutation SHAP over attack probabilities with a fixed training background.
    def predict(values: np.ndarray) -> np.ndarray:
        return model.predict_proba(pd.DataFrame(values, columns=train.columns))[:, 1]

    estimator = model[-1]
    jobs = getattr(estimator, "n_jobs", None)
    if jobs:
        estimator.n_jobs = 1
    try:
        explainer = shap.PermutationExplainer(
            predict,
            shap.maskers.Independent(
                train.sample(min(200, len(train)), random_state=seed), max_samples=200
            ),
            seed=seed,
        )
        values = explainer(
            test.sample(min(1000, len(test)), random_state=seed),
            max_evals=5 * (2 * train.shape[1] + 1),
        )
    finally:
        if jobs:
            estimator.n_jobs = jobs
    ranks = pd.Series(
        np.abs(values.values).mean(axis=0), index=train.columns
    ).sort_values()
    ax = ranks.plot.barh(
        figsize=(9, 5), xlabel="Mean absolute SHAP (attack probability)"
    )
    ax.figure.tight_layout()
    ax.figure.savefig(out)
    plt.close(ax.figure)
    return ranks.to_dict()
