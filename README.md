# RouteIQ

An AI-assisted educational prototype for routing customer support messages to departments using supervised machine learning.

## Architecture

Message → TF-IDF features → logistic regression → score threshold → department or human review.

Five intents: billing, delivery, technical support, refund and general enquiry. The dataset contains 40 synthetic examples (8 per intent), not real customer records.

## Run locally

Python 3.11 recommended.

```sh
pip install -r requirements.txt
python -m pytest -q
python evaluate.py
python app.py
```

Open the local Gradio URL printed by the application. On Colab, clone this repository, install dependencies, then import router and call train() and route(model, message). Use synthetic messages only.

## Evaluation

The evaluation script uses stratified four-fold cross-validation with TF-IDF fitted inside each fold. It prints precision, recall and F1. Tests cover data, blank input, unknown input, prediction and threshold handling. GitHub Actions runs these checks. No performance result is claimed until execution is verified.

## Limitations

Tiny synthetic dataset, English only, single intent per message. The 0.40 threshold is a heuristic, not calibrated confidence. Unknown or ambiguous messages can still be misclassified. This is not a production system or a real ticket integration. The next steps are larger representative data, independent test data and threshold tuning.
