"""High-level inference: load a trained model and produce a full analysis of one article."""
from pathlib import Path

import pandas as pd

from .explain.sentences import sentence_attribution
from .text.stylometry import extract

DEFAULT_MODELS_DIR = Path("models")


def load_model(kind: str = "baseline", models_dir=DEFAULT_MODELS_DIR):
    models_dir = Path(models_dir)
    if kind == "baseline":
        from .models.baseline import BaselineModel
        return BaselineModel.load(models_dir)
    if kind == "transformer":
        from .models.transformer import TransformerModel
        return TransformerModel.load(models_dir / "transformer")
    raise ValueError(f"unknown model kind: {kind}")


def analyze(model, title: str, text: str, explain_sentences: bool = True,
            abstain_margin: float | None = None) -> dict:
    """Score one article and return probability, label, style signals and explanations."""
    df = pd.DataFrame([{"title": title, "text": text}])
    p = float(model.predict_proba(df)[0])
    margin = float(getattr(model, "abstain_margin", 0.0) if abstain_margin is None else abstain_margin)
    abstained = bool(margin > 0.0 and abs(p - model.threshold) < margin)
    label = "uncertain (verify source)" if abstained else ("likely fake" if p >= model.threshold else "likely real")
    result = {
        "p_fake": p,
        "label": label,
        "abstained": abstained,
        "abstain_margin": margin,
        "threshold": model.threshold,
        "style": extract(title, text),
    }
    if explain_sentences:
        result["sentences"] = sentence_attribution(model.predict_proba, title, text)
    if getattr(model, "kind", "") == "baseline":
        from .explain.linear import contributions
        result["features"] = contributions(model, title, text)
    return result
