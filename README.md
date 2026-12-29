# Insurance Expense Prediction

An end-to-end regression project that estimates medical expenses from age, sex, BMI, number of children, smoking status and region. The name of the original repository refers to premium prediction, but the dataset target is `expenses`, not an actual insurance premium.

## Run locally

```bash
python -m venv .venv
# Activate the virtual environment for your OS
pip install -r requirements.txt
python train.py
python app.py
```

Open http://127.0.0.1:5000. Use fictional input values. The application does not require database credentials.

## Approach

- Data: existing `notebook/data/insurance.csv`; its original provenance and license have not been independently verified.
- Preprocessing: numeric scaling and categorical one-hot encoding inside an sklearn pipeline.
- Model selection: compare linear regression, random forest and gradient boosting by five-fold cross-validation on the training data only.
- Evaluation: a fixed 80/20 split, with MAE, RMSE and R² on the untouched holdout.
- Serving: Flask form with input validation, using the locally generated pipeline.

Run `python train.py` to reproduce the evaluation in `artifacts/metrics.json`. The fitted model is generated locally rather than downloading an unknown serialized model. The six predictor inputs do not include the target variable.

Reference run (fixed split): RandomForestRegressor, 1,069 training rows and 268 holdout rows; holdout R² 0.901, MAE 2,483 and RMSE 4,258 (dataset units). These results describe only this particular dataset and split.

This is a portfolio learning project, not a validated production insurance model or an insurance quote. No claim is made that its predictions generalize to other populations, and model fairness has not been established. Use only fictional values in the demo.
