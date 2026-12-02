# Credit scoring for digital loans: production model and scoring API

Predicting loan default for an asset manager that co-funds digital loans in Kenya and Ghana, using data from the
[Zindi African Credit Scoring Challenge](https://zindi.world/competitions/african-credit-scoring-challenge/).
This repository holds the **production model**: a probability of default (PD) computed only from what is known when a
loan is approved, turned into a points score, risk bands and a decision, and served by a tested, containerised API.

## Results at a glance

| | Production model (P1) |
| --- | --- |
| Purpose | Lending decisions: PD, score, risk band, decision with reasons |
| Features | 9: amount, term, new/repeat, lender share, lender, product, 3 label-free history features. **Nothing derived from amounts to be repaid** |
| Validation (loan-grouped 5-fold) | ROC AUC 0.872 (Gini 0.74), better than default settings in 5 of 5 folds; top 10% of scores holds 61% of defaults |
| Held-out lenders | Mean ROC AUC 0.714 |
| Forward in time (train < 2023, score 2023-24) | ROC AUC 0.596; PD level restored by recalibration (2024: 8.4% predicted vs 8.7% actual) |
| Scorecard | Bands A-E: 0.18% → 19.0% default (103×), calibrated in every band; Gini 0.74, KS 0.58 |
| Serving | FastAPI + Docker; API PDs match the research code on all 18,594 test loans |

**Why nothing derived from amounts to be repaid?** Within the same product and term, repaid loans carry the contract
price and defaulted loans carry far more (markup 0.7% vs 41.2% for 7-day Type_1 loans). Those fields very likely include
charges added after default, so they would leak the outcome into a model used at approval time. Notebook 03 shows the
test; every production feature set excludes them.

## Repository layout

```
01_data_understanding.ipynb  grain (customer → loan → lender share), segments, vintages, the Ghana gap, data quality
02_validation.ipynb          adversarial validation, five validation schemes, fixed folds, production baseline
03_features.ipynb            why repayment-derived fields are excluded; production feature families; sensitivity tests
04_modelling.ipynb           tuning for ranking, logistic benchmark, calibration in time and forward
05_scorecard.ipynb           score scale (600 at 50:1, PDO 20), bands A-E, policy, stress tests, test-set application
src/                         research code: features.py, evaluate.py (nested validation), modeling.py, scorecard.py
credit_scoring/              production package: features, pipeline, scorecard, train, recalibrate, monitoring
api/                         FastAPI service
artifacts/                   trained production model and its configuration
tests/                       48 tests: scorecard, features, training-serving parity, API, monitoring
outputs/                     folds, experiment log, feature set, model settings, scores, scorecard tables
docs/                        review deck: Credit_Scoring_Production_Model_Review.pptx
MODEL_CARD.md                intended use, performance, limitations
MONITORING.md                monthly monitoring routine and action thresholds
RUNNING.md                   step-by-step guide: local .venv or Docker on Windows
```

`src/features.py` also computes pricing features from `Total_Amount_to_Repay`. They exist only so notebook 03 can show
why they are excluded; no production feature set, model or API input uses them.

The `protocol` column of `outputs/experiments.csv` says how each number was produced: `v2-nested` (reported numbers,
thresholds chosen without the scored fold), `v2-screen-B` (fast screening, never reported), `v1-notebook02` (the
notebook 02 baseline comparison).

## Data

The competition data is not redistributed here. Download `Train.csv` and `Test.csv` from the
[competition page](https://zindi.world/competitions/african-credit-scoring-challenge/) and place them in the repository
root. `economic_indicators.csv` (World Bank indicators provided with the competition) is included.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt

# research notebooks, in order (03 takes about 40 minutes, 04 about 20)
for nb in 01_data_understanding 02_validation 03_features 04_modelling 05_scorecard; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $nb.ipynb
done

python -m credit_scoring.train         # writes artifacts/ (about 15 s)
pytest                                 # 48 tests
uvicorn api.main:app --reload          # http://127.0.0.1:8000 opens the API docs
```

Or run the API in Docker: `docker build -t credit-scoring-api .` then `docker run -p 8000:8000 credit-scoring-api`.
Full instructions, request examples and troubleshooting: [RUNNING.md](RUNNING.md).

## Method in brief

1. **Validation first.** Adversarial validation shows Kenya test is the same population as train (AUC 0.50) and Ghana
   is not. The primary scheme groups by loan, mirroring how Kenya test was split; guardrails cover new customers,
   forward-in-time loans and held-out lenders (a Ghana proxy). A change counts only if it beats one fold standard
   deviation or wins 4 of 5 folds without hurting a guardrail.
2. **Production-safe features.** Every field derived from amounts to be repaid is excluded. Label-free customer history
   (number of earlier loans, days since the last one, size relative to earlier loans) lifts ranking from ROC AUC 0.80
   to 0.86. Label-based history is excluded: it would make every Ghana borrower look like a first-timer. USD amounts
   (+0.001) and macro indicators (+0.002 on top of P1, 3 of 5 folds) gain nothing beyond the noise.
3. **Tuning for ranking.** Shallow trees with at least 200 loans per leaf rank better in all five folds and on
   held-out lenders, without losing forward ranking.
4. **Calibration.** Calibrated in time. Forward, the population changed: the safe 7-day Type_1 product was only
   disbursed from July to December 2022. Platt scaling on recent outcomes restores the PD level.
5. **Scorecard.** Five bands on round score cut-offs fixed before looking at outcomes, a policy per band, and overlays
   that refer new markets and unseen lenders or products to manual review.
6. **Production.** A stateless API: each request carries the application and the customer's earlier loans. Parity tests
   prove the API reproduces the research pipeline exactly; monitoring turns the forward findings into a monthly routine.

## Known limitations

Forward ranking on the post-2022 product mix is weak (AUC 0.596); band C under-predicts outside the main product;
Ghana has no labels and amounts are in local currency, so every Ghana loan is referred; loss given default is assumed
100%; the client's days-past-due default definition is unknown. Details and next steps are in
[MODEL_CARD.md](MODEL_CARD.md).

## Related

The competition model (which keeps the leaderboard-only pricing fields) lives in a separate repository,
`credit-scoring-competition`.

## Acknowledgement

Developed during the 3MTT Mentorship Program.
