# NewsGuard NLP: fake-news detection that checks its own shortcuts

A fake-news classifier built around one question: **is the model detecting misinformation, or just
the fingerprints of the outlet that published it?** It follows the same end-to-end shape as a
classic text-classification project (data, baseline, transformer, evaluation, explanations, demo
app) but changes what is modeled and how it is tested.

> **What it can and cannot do.** It scores *writing style and wording*. It cannot fact-check a
> claim, and a well-written falsehood will pass. Use the output as a prompt to verify the source.

## How this differs from a spam classifier

| | Spam detector | NewsGuard NLP |
|---|---|---|
| Text | Short SMS | Long articles: headline + body |
| Main risk | Obfuscation (`fr33`) | **Source leakage** (datelines, photo credits) and style-only shortcuts |
| Preprocessing | De-leetspeak | `scrub_artifacts` removes outlet fingerprints; `clean` normalizes the rest |
| Features | TF-IDF | TF-IDF + **stylometry** (caps, `!`, loaded words, attribution, quotes) |
| Transformer input | One string | **Headline / body as a sentence pair**, only the body is truncated |
| Key experiments | Clean vs obfuscated | **Ablation** (scrub x style), **leave-one-outlet-out**, **presentation perturbations** |
| Explanations | SHAP tokens | **Sentence occlusion** (model-agnostic) + feature contributions |

## Layout

```
newsguard-nlp/
├── pyproject.toml
├── data/sample/              synthetic demo CSV (generated, not real news)
├── src/newsguard/
│   ├── cli.py                python -m newsguard <command>
│   ├── analyze.py            load a model, analyze one article
│   ├── data/                 loaders.py  splits.py (dedupe + stratified)  sample.py
│   ├── text/                 cleaning.py (scrub + clean)  stylometry.py
│   ├── models/               baseline.py  transformer.py
│   ├── evaluation/           metrics.py  robustness.py  generalization.py
│   ├── explain/              sentences.py (occlusion)  linear.py (n-gram contributions)
│   └── app/streamlit_app.py
└── tests/
```

## Quick start (works offline, scikit-learn only)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ,app for the Streamlit UI and ,transformer for DistilBERT

newsguard train-baseline --min-precision 0.8 --calibrate isotonic --augment
newsguard evaluate                  # test metrics + perturbation robustness + risk-coverage + SVG plots
newsguard ablation                  # does scrubbing outlet tags change the score?
newsguard leakage-check --data data/sample/sample_news.csv --source-col source
newsguard cross-source --data data/sample/sample_news.csv --source-col source
newsguard predict --title "SHOCKING truth!!!" --text "They are hiding it. Share now!"
newsguard serve --port 8000         # aiohttp Web UI & REST API (/health, /api/analyze, /api/batch)
pytest                              # 21 tests
```

Without installing, prefix commands with `PYTHONPATH=src python -m newsguard ...`.

Demo app: `pip install -e ".[app]"` then `streamlit run src/newsguard/app/streamlit_app.py`.

## Using real data

The bundled sample is **synthetic**: template-generated text from four fictional outlets, with 15%
of articles deliberately written "against type". It exists so the code and tests run offline.
**Metrics on it say nothing about real fake-news detection.** For real results, pick a dataset:

```bash
# one CSV with title, text, label (and optionally an outlet column)
newsguard train-baseline --data news.csv --label-col label --fake-label fake --source-col outlet

# two files, one per class (the common Fake.csv / True.csv layout)
newsguard train-baseline --fake-csv Fake.csv --real-csv True.csv

# a Hugging Face dataset: check which label value means "fake" before trusting results
newsguard train-baseline --hf <dataset-name> --label-col label --fake-label 0
```

Datasets built by scraping real news from one outlet and fake news from others are prone to the
leakage this project tests for, so compare `ablation` results and look at `cross-source`.

## Transformer (untested here)

```bash
pip install -e ".[transformer]"
newsguard train-transformer --epochs 2 --max-len 256   # ~minutes on GPU, much slower on CPU
newsguard evaluate --model transformer
```

The transformer module was written against the `transformers>=4.41` API and compile-checked, but
it was **not executed** when this project was assembled (the build sandbox had no access to
PyPI or model hubs). Expect to fix small version-specific issues on first run.

## What the demo run shows (synthetic data, so only the *behaviors* matter)

Ablation, test ROC-AUC. The sample plants an outlet dateline on real articles:

| Scrub outlet tags | Stylometry | ROC-AUC |
|---|---|---|
| no | no | 0.830 |
| no | yes | 0.835 |
| **yes** | no | 0.736 |
| **yes** | yes | 0.728 |

Leaving the tag in inflates the score by ~0.1 AUC. That is the leakage effect the project
is designed to expose. Perturbation tests (scrubbed baseline): shouting the headline raises
mean P(fake) by +0.56 and costs ~13 F1 points; the model trained *without* scrubbing also loses
F1 when the outlet tags are stripped at test time. `zero_width_title` and `strip_outlet_tags`
show ~0 for the scrubbed model because preprocessing neutralizes them by design.

Reproduce with the commands above and fill in your own table from `reports/`.

## Results to fill in (real dataset)

| Model | F1 | ROC-AUC | F1, held-out outlet | Worst perturbation drop |
|---|---|---|---|---|
| TF-IDF + stylometry | | | | |
| DistilBERT | | | | |

## Ideas to extend

- Add a second real dataset and train on one, test on the other (strongest generalization test).
- Swap in a multilingual encoder (`xlm-roberta-base`, `google/muril-base-cased`) for Hindi or Hinglish news.
- Add claim-level features: named-entity counts, quote attribution patterns, source-citation links.
- Calibrate probabilities (isotonic) and report coverage when abstaining on low-confidence cases.
