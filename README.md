# EdNet-KT3 Student Performance Prediction

End-to-end Machine Learning project predicting whether a student will answer their next question correctly using the **EdNet-KT3** dataset (~23.31M cleaned question responses across 296,701 students).

## Results (Same 500k Unseen Future Test Sample)

| Model | AUC | LogLoss | Accuracy (%) | Brier |
| :--- | :---: | :---: | :---: | :---: |
| Baseline SGD | 0.6077 | 0.6678 | 59.22% | 0.2376 |
| KC-Aware SGD | 0.6270 | 0.6604 | 60.15% | 0.2341 |
| **HistGradientBoosting + `q_diff`** | **0.7334** | **0.5906** | **67.33%** | **0.2044** |

![Final 3-Model Comparison](day7_final_comparison.png)

## Project Structure
* `ednet_kt3_pipeline.ipynb` — Data inspection, cleaning, leakage-free feature engineering, model training & evaluation.
* `app.py` — FastAPI backend serving live predictions (`POST /predict-student` and `POST /record-answer`).
* `index.html` — Minimal 2-input web UI (`student_id` + `question_id`).
* `ednet_kt3_hgb.joblib` — Trained `HistGradientBoostingClassifier` + training-only question difficulty lookup map.
* `day5_evaluation.png` & `day7_final_comparison.png` — ROC, Calibration, and Feature Importance charts.

## Run Locally
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload