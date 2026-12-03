"""Feature-level explanations for the linear baseline."""
import numpy as np
import pandas as pd
from scipy import sparse

from ..models.baseline import BaselineModel, prepare


def _parts(model: BaselineModel):
    return model.pipeline.named_steps["features"], model.pipeline.named_steps["clf"]


def contributions(model: BaselineModel, title: str, text: str, k: int = 10) -> pd.DataFrame:
    """Top-k features by |coefficient x value| for one article.

    Columns: block (word / char / style), feature, contribution (log-odds toward 'fake').
    """
    features, clf = _parts(model)
    row = pd.DataFrame([{"title": title, "text": text}])
    X = features.transform(prepare(row, model.scrub))
    x = X.toarray()[0] if sparse.issparse(X) else np.asarray(X)[0]
    contrib = x * clf.coef_[0]
    names = features.get_feature_names_out()
    df = pd.DataFrame({
        "block": [n.split("__", 1)[0] for n in names],
        "feature": [n.split("__", 1)[1] for n in names],
        "contribution": contrib,
    })
    df = df[df["contribution"] != 0]
    return df.reindex(df["contribution"].abs().sort_values(ascending=False).index).head(k).reset_index(drop=True)


def global_top_words(model: BaselineModel, k: int = 15):
    """Most 'fake' and most 'real' word n-grams overall (coefficient ranking)."""
    features, clf = _parts(model)
    names = features.get_feature_names_out()
    coef = clf.coef_[0]
    mask = np.array([n.startswith("word__") for n in names])
    words = np.array([n.split("__", 1)[1] for n in names])[mask]
    c = coef[mask]
    order = np.argsort(c)
    return {"fake": list(words[order[::-1][:k]]), "real": list(words[order[:k]])}
