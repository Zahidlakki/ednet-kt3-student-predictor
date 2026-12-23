import time
import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = r"D:\ED-Net\ednet_kt3_hgb.joblib"

# Load the saved winning model & question difficulty map once on startup
art = joblib.load(MODEL_PATH)
model = art["model"]
feature_cols = art["feature_cols"]
q_diff_map = art["q_diff_map"]
global_acc = float(art["global_acc"])

app = FastAPI(title="EdNet-KT3 Student Performance API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------
# In-memory student history store (replace with PostgreSQL in prod)
# Each student stores a list of past attempts:
#   {"item_id": ..., "is_correct": 0/1, "part": 1..7, "tag": ..., "ts": float}
# ------------------------------------------------------------------
STUDENT_HISTORY = {
    "sebat": [
        {"item_id": "q101", "is_correct": 1, "part": 5, "tag": 74, "ts": time.time() - 300},
        {"item_id": "q102", "is_correct": 0, "part": 5, "tag": 71, "ts": time.time() - 240},
        {"item_id": "q103", "is_correct": 1, "part": 5, "tag": 74, "ts": time.time() - 180},
        {"item_id": "q104", "is_correct": 1, "part": 2, "tag": 12, "ts": time.time() - 60},
    ]
}


def compute_features_from_history(student_id: str, question_id: str, part: int = 5, tag: int = 74, is_mobile: int = 1, num_tags: int = 1):
    history = STUDENT_HISTORY.get(student_id.lower(), [])
    now = time.time()

    # Overall student history (Laplace-smoothed with global prior)
    user_prior_attempts = len(history)
    user_prior_correct = sum(h["is_correct"] for h in history)
    user_prior_acc = (user_prior_correct + global_acc * 5.0) / (user_prior_attempts + 5.0)

    if history:
        prev_is_correct = int(history[-1]["is_correct"])
        time_since_prev_sec = float(min(max(now - history[-1]["ts"], 0.0), 3600.0))
    else:
        prev_is_correct = -1
        time_since_prev_sec = 0.0

    # Part-level mastery
    part_hist = [h for h in history if h["part"] == part]
    part_prior_attempts = len(part_hist)
    part_prior_correct = sum(h["is_correct"] for h in part_hist)
    part_prior_acc = (part_prior_correct + global_acc * 3.0) / (part_prior_attempts + 3.0)

    # Tag/KC-level mastery
    tag_hist = [h for h in history if h["tag"] == tag]
    tag_prior_attempts = len(tag_hist)
    tag_prior_correct = sum(h["is_correct"] for h in tag_hist)
    tag_prior_acc = (tag_prior_correct + global_acc * 3.0) / (tag_prior_attempts + 3.0)

    # Question difficulty (fallback to global prior if unseen question ID)
    q_known = question_id in q_diff_map
    q_prior_acc = float(q_diff_map.get(question_id, global_acc))

    row_dict = {
        "user_prior_attempts": user_prior_attempts,
        "user_prior_acc": user_prior_acc,
        "prev_is_correct": prev_is_correct,
        "time_since_prev_sec": time_since_prev_sec,
        "is_mobile": is_mobile,
        "part": part,
        "part_prior_attempts": part_prior_attempts,
        "part_prior_acc": part_prior_acc,
        "tag_prior_attempts": tag_prior_attempts,
        "tag_prior_acc": tag_prior_acc,
        "num_tags": num_tags,
        "q_prior_acc": q_prior_acc,
    }
    return row_dict, q_known


# ------------------------------------------------------------------
# Request Models
# ------------------------------------------------------------------
class SimplePredictRequest(BaseModel):
    student_id: str = Field(..., example="sebat")
    question_id: str = Field(..., example="q5012")


class RecordAnswerRequest(BaseModel):
    student_id: str = Field(..., example="sebat")
    question_id: str = Field(..., example="q5012")
    is_correct: int = Field(..., ge=0, le=1, example=1)
    part: int = Field(5, ge=1, le=7)
    tag: int = Field(74, ge=0)


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------
@app.get("/")
def health_check():
    return {
        "status": "online",
        "model": "HistGradientBoosting + q_diff",
        "questions_indexed": len(q_diff_map),
        "students_tracked": len(STUDENT_HISTORY),
        "global_acc_prior": round(global_acc, 4),
    }


@app.post("/predict-student")
def predict_student(req: SimplePredictRequest):
    row_dict, q_known = compute_features_from_history(req.student_id, req.question_id)

    X = np.array([[row_dict[col] for col in feature_cols]], dtype=np.float32)
    prob_correct = float(model.predict_proba(X)[0, 1])

    if prob_correct >= 0.70:
        label = "Likely Correct"
    elif prob_correct >= 0.50:
        label = "Uncertain / Slight Edge Correct"
    else:
        label = "At Risk / Likely Incorrect"

    return {
        "student_id": req.student_id,
        "question_id": req.question_id,
        "student_past_attempts": row_dict["user_prior_attempts"],
        "student_smoothed_acc": round(row_dict["user_prior_acc"], 4),
        "question_found_in_train": q_known,
        "question_difficulty_acc": round(row_dict["q_prior_acc"], 4),
        "predicted_prob_correct": round(prob_correct, 4),
        "predicted_percent": f"{prob_correct * 100:.2f}%",
        "prediction": int(prob_correct >= 0.50),
        "insight": label,
    }


@app.post("/record-answer")
def record_answer(req: RecordAnswerRequest):
    sid = req.student_id.lower()
    STUDENT_HISTORY.setdefault(sid, []).append({
        "item_id": req.question_id,
        "is_correct": req.is_correct,
        "part": req.part,
        "tag": req.tag,
        "ts": time.time(),
    })
    return {
        "status": "saved",
        "student_id": req.student_id,
        "total_attempts": len(STUDENT_HISTORY[sid]),
    }