"""
predict.py - prediction helpers.

KEPT from your original file:
    predict_patient(input_dict)   - the old function, unchanged in behaviour (old model files).
                                    The new app does not call it any more (see "why" below).

NEW:
    get_model()        loads the new calibrated model (models/risk_model.joblib); trains it if missing
    predict_risk()     risk %, band, condition, colour, "why" factors and clinical flags
    clinical_flags()   your hand-written clinical rules, now using the dataset's units
    parse_form()       reads and validates the vitals form (blank = missing, not zero)

Why the old function was replaced (simple English):
  1. It was fed WBC 3000-20000 and platelets 100000-300000, but the training data uses
     thousands per microlitre (WBC ~11, platelets ~175). That made predictions meaningless.
  2. Blank form fields crashed the page, and the doctor's "Predict" button sent zeros.
  3. Its "5 or more flags = Critical" rule marked about HALF of all patients as Critical,
     and the ones it added (beyond the model) died at only ~4%. It is now information only.
"""
import math
import os

import joblib
import numpy as np
import pandas as pd

from ml.features import FEATURES, INFO, KEYS, DB_COL

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "models", "risk_model.joblib")

# ---------------------------------------------------------------------------
# ORIGINAL FUNCTION (kept). Old model files are now loaded only when called.
# ---------------------------------------------------------------------------
_legacy = {}


def _load_legacy():
    if not _legacy:
        _legacy["model"] = joblib.load(os.path.join(BASE, "icu_model.pkl"))
        _legacy["scaler"] = joblib.load(os.path.join(BASE, "scaler.pkl"))
        _legacy["imputer"] = joblib.load(os.path.join(BASE, "imputer.pkl"))
        _legacy["feature_names"] = joblib.load(os.path.join(BASE, "feature_names.pkl"))
    return _legacy


def predict_patient(input_dict):
    L = _load_legacy()
    df = pd.DataFrame([input_dict])
    df = df.reindex(columns=L["feature_names"])
    data = L["imputer"].transform(df)
    data = L["scaler"].transform(data)
    risk = L["model"].predict_proba(data)[0][1]
    risk_percent = round(risk * 100, 2)
    if risk_percent < 40:
        condition, color = "Normal", "green"
    elif risk_percent < 70:
        condition, color = "Moderate", "orange"
    else:
        condition, color = "Critical", "red"
    return {"risk": risk_percent, "condition": condition, "color": color, "causes": []}


# ---------------------------------------------------------------------------
# NEW: model loading
# ---------------------------------------------------------------------------
_model = None


def get_model():
    """Loads models/risk_model.joblib. If the file is missing or was saved by an
    incompatible scikit-learn version, it is re-trained automatically (about 1 minute)."""
    global _model
    if _model is not None:
        return _model
    try:
        _model = joblib.load(MODEL_PATH)
        return _model
    except Exception as err:                       # missing file or version mismatch
        print(f"[predict] Could not load model ({err.__class__.__name__}). Training a new one - please wait ...")
        from ml import train_compare
        train_compare.main()
        _model = joblib.load(MODEL_PATH)
        return _model


# ---------------------------------------------------------------------------
# NEW: clinical flags (your original rules, units fixed to match the dataset)
# ---------------------------------------------------------------------------
_RULES = [
    ("HR_highest",      lambda x: x > 120,  "High Heart Rate (Tachycardia)"),
    ("HR_highest",      lambda x: x < 50,   "Low Heart Rate (Bradycardia)"),
    ("Temp_highest",    lambda x: x > 38,   "Fever (High Temperature)"),
    ("Temp_highest",    lambda x: x < 35,   "Hypothermia (Low Temperature)"),
    ("NISysABP_lowest", lambda x: x < 90,   "Low Blood Pressure"),
    ("NIMAP_lowest",    lambda x: x < 65,   "Low Mean Arterial Pressure"),
    ("WBC_last",        lambda x: x > 12,   "Possible Infection (High WBC)"),
    ("WBC_last",        lambda x: x < 4,    "Low Immunity (Low WBC)"),
    ("Creatinine_last", lambda x: x > 1.5,  "Kidney Dysfunction"),
    ("BUN_last",        lambda x: x > 20,   "Kidney Stress (High BUN)"),
    ("Na_last",         lambda x: x < 135,  "Low Sodium (Hyponatremia)"),
    ("Na_last",         lambda x: x > 145,  "High Sodium (Hypernatremia)"),
    ("K_last",          lambda x: x < 3.5,  "Low Potassium"),
    ("K_last",          lambda x: x > 5.0,  "High Potassium"),
    ("Glucose_highest", lambda x: x > 180,  "High Blood Sugar"),
    ("Glucose_highest", lambda x: x < 70,   "Low Blood Sugar"),
    ("Platelets_last",  lambda x: x < 150,  "Low Platelets (Bleeding Risk)"),
    ("HCT_last",        lambda x: x < 30,   "Low Hematocrit (Anemia)"),
    ("pH_last",         lambda x: x < 7.35, "Acidosis"),
    ("pH_last",         lambda x: x > 7.45, "Alkalosis"),
    ("PaO2_last",       lambda x: x < 60,   "Low Oxygen Level (Hypoxia)"),
    ("PaCO2_last",      lambda x: x > 45,   "Respiratory Issue (High CO2)"),
]


def _isnum(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def clinical_flags(values):
    return [msg for key, test, msg in _RULES if _isnum(values.get(key)) and test(values[key])]


# ---------------------------------------------------------------------------
# NEW: cleaning / parsing
# ---------------------------------------------------------------------------
def clean_value(key, v):
    """None/NaN if the value is missing or impossible for a human, else a float."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float("nan")
    if math.isnan(v):
        return v
    if key in ("SAPS-I", "SOFA") and v == -1:        # dataset code for "not recorded"
        return float("nan")
    if v < INFO[key]["lo"] or v > INFO[key]["hi"]:
        return float("nan")
    return v


def db_row_to_values(row):
    """Converts a `vitals` table row (dict) to {model_key: float/NaN}.
    Old rows saved by the previous version may hold WBC/platelets in cells/uL (x1000 too big);
    those are converted to thousands/uL here. Impossible values (e.g. the zeros the old
    doctor 'Predict' button saved) become missing."""
    out = {}
    for k in KEYS:
        v = row.get(DB_COL[k])
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = float("nan")
        if k == "WBC_last" and v > 200:
            v = v / 1000.0
        if k == "Platelets_last" and v > 1500:
            v = v / 1000.0
        out[k] = clean_value(k, v)
    return out


def parse_form(form):
    """Reads the vitals form. Blank fields are allowed (treated as missing).
    Returns (values, errors, raw_text). A typed number outside human limits is an error."""
    values, errors, raw = {}, [], {}
    for k in KEYS:
        name = DB_COL[k]
        text = (form.get(name) or "").strip()
        raw[name] = text
        if text == "":
            values[k] = float("nan")
            continue
        try:
            v = float(text)
        except ValueError:
            errors.append(f"{INFO[k]['label']}: '{text}' is not a number.")
            values[k] = float("nan")
            continue
        if k in ("SAPS-I", "SOFA") and v == -1:
            values[k] = float("nan")
            continue
        if not (INFO[k]["lo"] <= v <= INFO[k]["hi"]):
            unit = f" {INFO[k]['unit']}" if INFO[k]["unit"] else ""
            errors.append(f"{INFO[k]['label']}: {v:g} is outside the allowed range "
                          f"{INFO[k]['lo']:g} to {INFO[k]['hi']:g}{unit}.")
            values[k] = float("nan")
            continue
        values[k] = v
    return values, errors, raw


def predict_risk(values):
    """Main entry point used by the app. `values` = {model_key: number or NaN}."""
    values = {k: clean_value(k, values.get(k)) for k in KEYS}
    res = get_model().predict_one(values)
    res["flags"] = clinical_flags(values)
    res["causes"] = res["flags"] or ["No clinical warning flags"]          # name used by old result.html
    res["missing"] = [INFO[k]["label"] for k in KEYS if not _isnum(values[k])]
    res["model"] = get_model().model_name
    return res
