"""Transformer model: title and body encoded as a sentence *pair*.

Requires the optional extras:  pip install -e ".[transformer]"

The title is segment A and the body is segment B, with truncation applied only to the body,
so a long article can never push the headline (a strong sensationalism signal) out of the input.
Training uses class-weighted cross-entropy.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..text.cleaning import scrub_artifacts


class TransformerModel:
    kind = "transformer"

    def __init__(self, directory, scrub: bool = True, max_len: int = 256):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.directory = Path(directory)
        meta_path = self.directory / "newsguard_meta.json"
        threshold, temperature, abstain_margin = 0.5, 1.0, 0.0
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            scrub = meta.get("scrub", scrub)
            max_len = meta.get("max_len", max_len)
            threshold = float(meta.get("threshold", threshold))
            temperature = float(meta.get("temperature", temperature))
            abstain_margin = float(meta.get("abstain_margin", abstain_margin))
        self.scrub, self.max_len = scrub, max_len
        self.threshold = threshold
        self.temperature = temperature
        self.abstain_margin = abstain_margin
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.directory)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.directory)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()

    @staticmethod
    def load(directory) -> "TransformerModel":
        return TransformerModel(directory)

    def save_meta(self) -> Path:
        meta_path = self.directory / "newsguard_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        meta.update({
            "scrub": self.scrub,
            "max_len": self.max_len,
            "threshold": float(self.threshold),
            "temperature": float(self.temperature),
            "abstain_margin": float(self.abstain_margin),
        })
        meta_path.write_text(json.dumps(meta, indent=2))
        return meta_path

    def _raw_logits(self, df: pd.DataFrame, batch_size: int = 32) -> np.ndarray:
        prep = scrub_artifacts if self.scrub else (lambda s: s or "")
        titles = [prep(t) for t in df["title"].fillna("")]
        texts = [prep(t) for t in df["text"].fillna("")]
        out = []
        with self._torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer(titles[i:i + batch_size], texts[i:i + batch_size],
                                     truncation="only_second", max_length=self.max_len,
                                     padding=True, return_tensors="pt").to(self.device)
                out.append(self.model(**enc).logits.cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, 2))

    def fit_temperature(self, val_df: pd.DataFrame) -> float:
        """Fit a scalar temperature on validation logits to reduce calibration error (ECE)."""
        from scipy.optimize import minimize_scalar

        logits = self._raw_logits(val_df)
        y = val_df["label"].values
        if len(logits) == 0:
            return 1.0

        def nll(temp):
            scaled = logits / max(temp, 1e-3)
            scaled -= scaled.max(axis=1, keepdims=True)
            probs = np.exp(scaled) / np.exp(scaled).sum(axis=1, keepdims=True)
            p = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0)
            return float(-np.mean(np.log(p)))

        res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
        self.temperature = float(res.x)
        return self.temperature

    def predict_proba(self, df: pd.DataFrame, batch_size: int = 32) -> np.ndarray:
        logits = self._raw_logits(df, batch_size=batch_size)
        if len(logits) == 0:
            return np.array([])
        scaled = logits / max(getattr(self, "temperature", 1.0), 1e-3)
        scaled -= scaled.max(axis=1, keepdims=True)
        exp = np.exp(scaled)
        return (exp[:, 1] / exp.sum(axis=1)).astype(float)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.threshold).astype(int)


def fine_tune(train: pd.DataFrame, val: pd.DataFrame, out_dir, model_name="distilbert-base-uncased",
              epochs=2, lr=3e-5, batch_size=16, max_len=256, scrub=True, seed=42) -> Path:
    import torch
    from sklearn.metrics import f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    set_seed(seed)
    out_dir = Path(out_dir)
    prep = scrub_artifacts if scrub else (lambda s: s or "")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class PairDataset(torch.utils.data.Dataset):
        def __init__(self, df):
            enc = tokenizer([prep(t) for t in df["title"].fillna("")],
                            [prep(t) for t in df["text"].fillna("")],
                            truncation="only_second", max_length=max_len)
            self.enc, self.labels = enc, df["label"].tolist()

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            item = {k: v[i] for k, v in self.enc.items()}
            item["labels"] = self.labels[i]
            return item

    counts = np.bincount(train["label"].values, minlength=2)
    weights = torch.tensor(len(train) / (2.0 * np.maximum(counts, 1)), dtype=torch.float)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels,
                                                     weight=weights.to(outputs.logits.device))
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        return {"f1": f1_score(labels, logits.argmax(-1))}

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"), num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=batch_size, per_device_eval_batch_size=64,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1", weight_decay=0.01,
        warmup_ratio=0.1, seed=seed, report_to="none", fp16=torch.cuda.is_available(),
    )
    trainer = WeightedTrainer(model=model, args=args, train_dataset=PairDataset(train),
                              eval_dataset=PairDataset(val), compute_metrics=compute_metrics,
                              data_collator=DataCollatorWithPadding(tokenizer))
    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(out_dir)
    (out_dir / "newsguard_meta.json").write_text(json.dumps({"scrub": scrub, "max_len": max_len,
                                                            "base": model_name}))
    return out_dir
