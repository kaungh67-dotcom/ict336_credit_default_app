# ICT336 Group 404 — Credit Card Default Risk Checker

Section 131 · educational demonstration using synthetic customer inputs.

The Streamlit application loads the supplied trained Setup B Random Forest pipeline (23 predictors, including SEX) and the paired model metadata. It preserves the model artifact rather than retraining it during deployment.

## Files

- `app.py`: Streamlit application, input validation, model predictions, charts and evaluation details.
- `model.joblib`: existing trusted trained pipeline; only load this trusted artifact.
- `model_info.json`: recorded training CV and same-hold-out evaluation, error analysis, permutation importance and fairness tables.
- `requirements.txt`: recorded model package versions plus Streamlit and matplotlib. Pin the exact Streamlit/matplotlib versions from the known working environment before the final reproducibility check if available.

## Run locally or on Render

Use a Python environment compatible with the recorded model package versions (`scikit-learn==1.6.1` in particular).

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Render, commit the files to the app repository root. Use build command `pip install -r requirements.txt` and start command `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`. If the existing working service uses other configuration, preserve it. Redeploy and check the public link in an incognito browser. Streamlit and matplotlib are not pinned because the exact live versions were not supplied.

## Recorded evaluation

Test F1 0.5318; precision 0.5344; recall 0.5291; ROC-AUC 0.7734. Same-test Dummy F1 0.2168; relative improvement 145.2% using the unrounded original evaluation. These are supplied recorded results, not a fresh evaluation in this packaging environment. The two success criteria were met in that run. Age-group gaps exceeded the proposed 5 pp screening threshold; sex-group gaps did not. See the model information panel for the counts and rates.

## Final checks

- Use fictional inputs only. Run each of the three presets; names describe payment behavior rather than asserting a particular score. Edit individual fields and confirm the next calculation uses the new values. Test zero payments, negative bill amounts, bounds and copy-history mode.
- Confirm the application loads the bundled model and the displayed metadata matches the final notebook. If regenerating the notebook's artifacts, deploy all artifacts from the same run and update final reported numbers if they differ.
- Check the public link and hosting configuration/logs. The code intentionally has no input persistence to files or a database, but Streamlit uses temporary session state and server-side logging/hosting privacy has not been independently verified.
- The 35% band is illustrative. The review flag follows the evaluated classifier's `predict()` at its 0.5 decision boundary. The model output is not a calibrated default probability or a basis for automatic credit decisions.

Source: Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. CC BY 4.0. Historical Taiwan 2005 data cannot establish suitability for modern banking.

## Validation status of this revision

Python syntax, metadata and feature schema, preset mappings, copied-history mapping, invalid input rejection and decision boundaries with synthetic stub predictions were checked. The original model file hash matches the supplied file. Actual predictions and the live Streamlit UI were not tested in this environment: the installed scikit-learn version differs from the model's recorded version and Streamlit is unavailable. Test the working deployment before presenting.
