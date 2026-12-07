# phishing-email-detection-tfidf
A comparative study of logistic regression and decision trees for phishing email detection using TF-IDF.

## Setup
Use Python 3.11 or newer. From the repository root:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Shared experiment contract
- Dataset: MeAJOR (obtain separately after verifying its license).
- Never commit raw emails or splits. Training and test labels: 1 = phishing, 0 = legitimate.
- `data/splits/train.csv`: id, text, label, group_id, fold (integer 0–4).
- `data/splits/test.csv`: id, text, label, group_id.
- Use the same group-safe 80/20 split and predefined five folds for both models.
- Fit the shared `src.features.make_tfidf(ngram_range)` inside each pipeline.
- Feature names: `unigram` (1,1), `unigram_bigram` (1,2).
- Seed: 42. Tune only on training data using phishing-class F1.
- Model handoff: `results/models/{model}_{features}.joblib` and
  `results/tuning/{model}_{features}.json`; model names: `logreg`, `tree`.

## Run Yasser's modules
Once Orlane supplies the training split:
```powershell
python -m src.train_tree
```
This fits both tree pipelines using the same five folds and saves the chosen parameters
and tree complexity. TF-IDF lowercases words and keeps placeholders such as [URL]
as separate tokens; minimum document frequency is 2, vocabulary cap is 30,000,
sublinear term frequency and L2 normalization are enabled.

After all four pipelines have been locked (including both logistic regression models)
and the group-safe test split is verified, run the final evaluation once:
```powershell
python -m src.evaluate
python -m src.interpret_tree
```
The evaluation saves aggregate metrics and four confusion matrices. Interpretation
uses stored predictions for representative errors and correct predictions. Models,
per-email predictions and interpretation outputs remain local because learned
terms may contain sensitive email content. Share only reviewed aggregate results.
Do not load untrusted joblib files.

## Ownership
- Orlane: data checks, splits, logistic regression, logistic regression interpretation.
- Yasser: TF-IDF, decision trees, evaluation, tree interpretation.
- Both: report and README.

The tests use fabricated text; they are not experimental results on MeAJOR.
