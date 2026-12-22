# Smart ICU Monitoring → AI Healthcare Prediction System

Smart ICU Monitoring System

Project Overview

Smart ICU Monitoring System is a machine learning-based healthcare application designed to monitor ICU patient vital signs and predict potential patient health risks.

Objectives

- Monitor important patient vital parameters.
- Predict patient risk using machine learning.
- Provide a web-based monitoring dashboard.
- Support healthcare professionals in patient monitoring.

Technologies Used

- Frontend: HTML, CSS, JavaScript
- Backend: Python, Flask
- Database: MySQL
- Machine Learning: Python, Scikit-learn, Pandas, NumPy

Key Features

- Patient data management
- ICU vital signs monitoring
- Machine learning-based risk prediction
- Web-based dashboard

System Architecture

Frontend → Flask Backend → Machine Learning Model → MySQL Database → Dashboard

How to Run

1. Clone this repository.
2. Install dependencies using "pip install -r requirements.txt".
3. Configure your local MySQL database.
4. Run the Flask application.
5. Open the application in your browser.

Future Enhancements

- Real-time patient monitoring
- Improved prediction accuracy
- Alert notifications

Disclaimer

This is an academic project and is not intended for clinical diagnosis or medical decision-making.

---------------------------------------------------------------------------------------------------

## 1. How to run (Windows + XAMPP)

1. Open **XAMPP Control Panel** → **Start MySQL**. (Your database `icu_db` with tables `users`, `patients`, `vitals` must exist, as before.)
2. Unzip this folder anywhere, e.g. `C:\smart_icu`.
3. **Easiest:** double-click `start_windows.bat`. It creates a virtual environment, installs the packages and starts the app.
   **Manual way** (Command Prompt inside the folder):
   ```
   py -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   python app.py
   ```
4. Open **http://127.0.0.1:5000** and log in with your existing admin / nurse / doctor accounts.

On the first start the app automatically: checks your `vitals` table, creates the one new table `prediction_history`,
loads the model, scores your old `vitals` rows into the history, and starts the 5-second live monitor.
If you changed the MySQL user/password, set them first (Command Prompt): `set DB_USER=root` and `set DB_PASSWORD=yourpassword`.

### See it working
| What | How |
|---|---|
| Vitals update every 5 s | Log in as **nurse** or **doctor**. Numbers, charts and risk change by themselves - no page reload. |
| Red alert | Press **Test alert** next to a patient. Within about 30-60 s the risk crosses the High cut-off: red flashing banner, flashing row, alarm sound. |
| Sound | Click **Enable alarm sound** once (browsers need a click). **Acknowledge alarm** silences it; the red banner stays while the patient is still critical. |
| Stop the fake data | **Pause simulated monitor** (so your manual entries are not replaced). **Recover** returns a patient to normal. |
| Manual prediction | Nurse → **Enter Vitals** → fill the form (blank = unknown) → Predict → result page with explanation. |
| Analytics | **Analytics dashboard** link: risk distribution, vital trends, model comparison, confusion matrices, feature importance. |

---------------------------------------------------------------------------------------------------

## 2. Architecture

![architecture](docs/architecture.png)

![5-second loop](docs/workflow_5s.png)

(The diagram sources are `docs/*.mmd`.)

**In one sentence:** every 5 seconds a background job makes a new reading for each patient → the model gives a risk % and band →
both are saved in MySQL → every open screen asks `/api/live` every 5 seconds and redraws; if any patient is **High**, the red alert shows.

### Files
```
app.py                  UPDATED  all your routes + roles + start-up (same URLs as before)
predict.py              UPDATED  your predict_patient() is kept; new predict_risk(), flags, form validation
templates/*.html        UPDATED  admin, nurse, doctor, vitals, result, login  (+ new dashboard.html, _alert.html)
static/style.css        unchanged (your theme)         static/script.js  unchanged (it was unused)
static/dashboard.css    NEW      extra styles          static/js/live.js NEW   5-second refresh + red alert + alarm
static/vendor/chart.umd.js NEW   Chart.js (local copy, works offline)
config.py db.py auth.py services.py simulator.py ml_routes.py     NEW  (see section 4)
ml/features.py preprocess.py risk_model.py train_compare.py        NEW  the machine-learning part
models/risk_model.joblib, models/sim_profiles.csv                   NEW  trained model
reports/                NEW      metrics.json, comparison table, confusion matrices, ROC, feature importance
sql/                    NEW      prediction_history.sql (the one new table), check_vitals_columns.sql
tests/                  NEW      automated tests (python tests/test_app.py)
train_model.py, icu_model.pkl, scaler.pkl, imputer.pkl, feature_names.pkl, *.csv   your originals, untouched
_original_backup/       copies of your original app.py, predict.py, templates, css, js
```

---------------------------------------------------------------------------------------------------

## 3. What changed and why (simple English)

### Problems found in the original code - now fixed
| # | Problem | Effect | Fix |
|---|---|---|---|
| 1 | **Wrong units.** The app and `predict.py` used WBC 3000-20000 and platelets 100000-300000, but your dataset uses thousands per µL (WBC ≈ 11, platelets ≈ 175). | The model saw numbers 1000× too big → **predictions were not meaningful**. | All units now match the dataset (`ml/features.py`); forms show units. |
| 2 | Random vitals jumped wildly every time, and age/weight changed every tick. | Unrealistic data. | `simulator.py`: smooth changes, age/weight from the patient record, occasional deterioration. |
| 3 | The scheduler and `/auto_check` were written **below `app.run()`**, so they never ran. | No automatic updates or alerts. | Started before the server runs; every **5 seconds** (was 5 minutes). |
| 4 | Doctor's **Predict** button posted an empty form → all values `0`, saved garbage. | Fake "predictions" on zeros. | Re-scores the patient's latest real vitals. |
| 5 | Blank form field → `float('')` crash (500 error). | Page crashed. | Blank = missing (imputed); typos and impossible values get a clear message. |
| 6 | `doctor.html` read `latest[23]`, `latest[24]` by position. | "Risk" showed glucose, "Condition" showed a number. | Columns are read by **name**. |
| 7 | One global DB connection shared by all requests and the background thread. | Random errors / mixed results. | `db.py` connection pool. |
| 8 | `nurse.html` refresh had a typo (`};` instead of `},`), `admin.html` delete confirm had `:` instead of `;`. | Refresh never worked; delete never asked. | Fixed; the page now updates in place instead of reloading. |
| 9 | `result.html` called `/auto_predict/<id>`, which did not exist. | 404 every time. | Route added; result page shows live status. |
| 10 | Refreshing the result page re-submitted the form. | Duplicate rows. | Redirect-after-save. |
| 11 | Only some routes checked the role; `/nurse` queried before checking. | Anyone could open pages. | `auth.py` checks the role on every page and API. |
| 12 | "5 or more flags ⇒ Critical" rule. | I tested it on your dataset: about **half of all patients** have ≥5 flags, and those the model did not already rate High died at only **4.1%**. It would turn half the ward red. | Flags are now shown as information ("Clinical flags") and no longer force Critical. |
| 13 | Old model: `class_weight='balanced'` inflated percentages, deep forest overfit (train AUC 0.98 vs test 0.78), and Logistic Regression was overwritten by Random Forest. | "60% risk" did not mean 60%. | Calibrated probabilities, tuned settings, all 3 models compared (section 5). |

### Kept exactly as before
All URLs (`/`, `/login`, `/admin`, `/add_patient`, `/nurse`, `/vitals/<id>`, `/predict/<id>`, `/doctor`, `/auto_update/<id>`, `/auto_check`,
`/delete_patient/<id>`, `/logout`), the three roles, your tables and their columns (`vitals` still gets a row per reading with `risk`
and `patient_condition` = Normal / Moderate / Critical), your theme (`style.css`), your `train_model.py` and old `.pkl` files.

---------------------------------------------------------------------------------------------------

## 4. What each new file does
| File | Purpose |
|---|---|
| `config.py` | Settings (DB host/user/password, 5-second interval, rows kept). Environment variables override. |
| `db.py` | Safe MySQL access (pool) + creates the new `prediction_history` table. |
| `auth.py` | `@login_required('nurse', ...)` role check. |
| `services.py` | Save/read logic: save reading, save history, live snapshot, trend, risk distribution, cleanup, back-fill. |
| `simulator.py` | Pretend bedside monitor (see section 6). |
| `ml_routes.py` | `/dashboard` and the JSON endpoints the screens poll. |
| `ml/features.py` | The 22 inputs: names, units, plausible limits - one list shared by form, DB, model, simulator. |
| `ml/preprocess.py` | Pandas/NumPy cleaning (−1 → missing, impossible values → missing), outlier clipping, imputer. |
| `ml/train_compare.py` | Trains + compares the 3 models, calibrates, picks bands, computes importance, saves everything. |
| `ml/risk_model.py` | The saved model object: probability, band, per-patient explanation. |

---------------------------------------------------------------------------------------------------

## 5. The machine learning

**Data** (`X_train_2025.csv`, `y_train_2025.csv`): 3,600 patients × 120 columns, all numeric, one row per patient. Target `In-hospital_death`:
503 died (13.97%), 3,097 survived. The model uses the same 22 measurements as your form. Missing values are common (e.g. PaO2/pH ≈ 24%).
`SAPS-I`/`SOFA` = −1 appears in 175/136 rows; **assumption: −1 means "not recorded"** (treated as missing; change `SENTINEL_MISSING` in `ml/features.py` if wrong).

**No invented labels.** The dataset only says died / survived. There are no low/moderate/high labels, so the model predicts the
**probability of in-hospital death** and the three bands are made by cutting that probability:

| Band | Cut-off (from training data only) | Test patients | Deaths | Observed death rate |
|---|---|---|---|---|
| Low | < 7.6% | 302 | 7 | 2.3% |
| Moderate | 7.6% - 31% | 334 | 59 | 17.7% |
| High (shown as **Critical**) | ≥ 31% | 84 | 35 | 41.7% |

Low = at least 90% of deaths are above it. High = death rate at least 3× the average (and ≥5% of patients), so the red alert stays meaningful.
Changing these is one function: `choose_bands()` in `ml/train_compare.py`.

**Models compared** (same split, same cleaning, 5-fold cross-validation for settings; 720 held-out test patients):
| Model | CV ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.762 | 0.750 | 0.733 | 0.292 | 0.634 | 0.400 |
| Decision Tree | 0.693 | 0.694 | 0.790 | 0.285 | 0.327 | 0.304 |
| **Random Forest (selected)** | **0.797** | **0.782** | 0.708 | 0.276 | 0.663 | 0.390 |

(Precision/recall/F1 are for predicting death at each model's own best-F1 threshold from training data. Confusion matrices: `reports/confusion_matrices.png`.)

**Be realistic about accuracy:** predicting ICU death from these summary measurements is hard. The new model's discrimination (AUC 0.78) is
about the same as your old model's (0.78 on the same kind of split). What improved is that the numbers now **mean something**
(calibrated: patients rated ~40% really do die about 40% of the time), the units are right, missing values are handled, and every result is explained.
It will sometimes rate a survivor High and a non-survivor Low - that is normal for this problem and the reason this must stay an educational tool.

**How leakage was avoided:** the 20% test set is split off first and used once, at the end. Imputer, outlier clipping and scaler live in a
pipeline refitted inside each cross-validation fold. Calibration and band cut-offs come from out-of-fold predictions on the training part. The winner was
chosen by cross-validation score, not test score. Each patient is one row, so the split is already patient-level (if you ever train on the
`vitals` history table, split by `patient_id`).

**Explainable AI:** two views. *Overall* - permutation importance (`reports/feature_importance.png`; BUN, age, heart rate, glucose lead).
*Per patient* - a "what if" test: for each measurement, replace it by the typical value and see how much the risk changes
("BUN = 89 raises risk by about 11 points"). No extra library and nothing leaves your computer.

**Important limit:** the model was trained on 48-hour summaries per patient (highest heart rate, last lab value...). Applying it to a new reading every 5 seconds
is a demonstration of the system, not a valid clinical use.

**Retrain:** `python -m ml.train_compare` (about 1 minute). Rebuilds `models/` and `reports/`. The app also does this automatically if the model file is missing.

---------------------------------------------------------------------------------------------------

## 6. The simulated monitor
No real device is connected, so `simulator.py` creates readings: each patient starts from a realistic combination of values (taken from the
held-out test patients of your dataset), drifts a little every 5 s, and on average about 1-2 times per hour starts to deteriorate towards a high-risk profile for
a few minutes and then recovers. **Test alert** forces a deterioration (reaches High in about 30-60 s). To use real data later, replace the call
`sim.step(...)` in `services.simulation_tick()` with your device input. To switch it off at start: `set SIMULATION_ENABLED=0`.
Simulated rows are limited to the newest 720 per patient (1 hour); manually entered rows are never deleted.

## 7. The one database change
New table **`prediction_history`** (id, patient_id, vitals_id, model_name, model_version, risk_percent, risk_band, top_factors, source, created_at).
*Why:* `vitals` only stores a risk number and a condition - it cannot say which model produced it or why, and changing it could break your queries.
*Safety:* your three tables are not altered. Created automatically (`sql/prediction_history.sql` if you prefer phpMyAdmin). Deleting a patient also deletes their history.

## 8. Troubleshooting
| Message | Fix |
|---|---|
| `Can't connect to MySQL` | Start MySQL in XAMPP; check `DB_USER` / `DB_PASSWORD`. |
| `Table vitals is missing columns` | Run `sql/check_vitals_columns.sql` and compare with your table. |
| `InconsistentVersionWarning` / model errors | `pip install -r requirements.txt` (pins scikit-learn 1.8.0) or run `python -m ml.train_compare`. |
| No alarm sound | Click **Enable alarm sound** once; check the browser tab is not muted. |
| Port 5000 busy | `set PORT=5001` then `python app.py`. |

## 9. Known limits
Passwords are still stored in plain text in `users` and the secret key is a default (set `SECRET_KEY`) - fine for a classroom demo, not for real use.
There is no CSRF protection. The dataset is small (3,600 patients). Flask's built-in server is for development only.
