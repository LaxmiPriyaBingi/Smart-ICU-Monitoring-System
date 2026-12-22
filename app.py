"""
app.py - Smart ICU Monitoring System -> AI Healthcare Prediction System.

Run with:   python app.py        then open  http://127.0.0.1:5000

EVERY route of your original app.py is still here with the same URL:
   /  /login  /admin  /add_patient  /nurse  /vitals/<id>  /predict/<id>  /auto_update/<id>
   /doctor  /delete_patient/<id>  /logout  /auto_check
and one that your result.html already called but did not exist:  /auto_predict/<id>

What changed (details in README.md, section "What changed and why"):
  * Database: no more single global connection - see db.py. Reads use column NAMES, not
    positions like latest[23] (that was showing the wrong numbers on the doctor page).
  * Prediction: calibrated Random Forest + explanation + risk bands - see predict.py / ml/.
  * Every prediction is also stored in the new prediction_history table.
  * The background job and the screens run every 5 SECONDS (it used to be 5 minutes; the job
    sat below app.run() and never started).
  * Role checks on every protected page.
"""
import logging
import os

from apscheduler.schedulers.background import BackgroundScheduler
from flask import Flask, jsonify, redirect, render_template, request, session

import config
import db
import services
from auth import login_required
from ml.features import DB_COL, FEATURES, INFO, KEYS
from ml_routes import bp as ml_blueprint
from predict import get_model, parse_form
from simulator import sim

app = Flask(__name__)
app.secret_key = config.SECRET_KEY
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.register_blueprint(ml_blueprint)
log = logging.getLogger("app")


# ---------------------------------------------------------------- LOGIN
@app.route("/")
def home():
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def login():
    username = request.form.get("username")
    password = request.form.get("password")
    role = request.form.get("role")
    user = db.query("SELECT * FROM users WHERE username=%s AND password=%s AND role=%s",
                    (username, password, role), one=True)
    if user:
        session["username"] = user["username"]
        session["role"] = user["role"]
        return redirect("/" + user["role"])
    return render_template("login.html", error="Invalid username, password or role."), 401


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")


# ---------------------------------------------------------------- ADMIN
@app.route("/admin")
@login_required("admin")
def admin():
    patients = db.query("SELECT * FROM patients ORDER BY id")
    return render_template("admin.html", patients=patients, error=request.args.get("error"))


@app.route("/add_patient", methods=["POST"])
@login_required("admin")
def add_patient():
    f = request.form
    name = (f.get("name") or "").strip()
    if not name:
        return redirect("/admin?error=Please+enter+a+name")
    db.execute("INSERT INTO patients(name,age,height,weight,bp) VALUES (%s,%s,%s,%s,%s)",
               (name, f.get("age"), f.get("height"), f.get("weight"), f.get("bp")))
    return redirect("/admin")


@app.route("/delete_patient/<int:id>", methods=["POST"])
@login_required("admin")
def delete_patient(id):
    db.execute("DELETE FROM prediction_history WHERE patient_id=%s", (id,))   # new child table first
    db.execute("DELETE FROM vitals WHERE patient_id=%s", (id,))               # your original order
    db.execute("DELETE FROM patients WHERE id=%s", (id,))
    sim.forget(id)
    return redirect("/admin")


# ---------------------------------------------------------------- NURSE
@app.route("/nurse")
@login_required("nurse")
def nurse():
    patients = db.query("SELECT id, name, age FROM patients ORDER BY id")
    return render_template("nurse.html", patients=patients, refresh=config.REFRESH_SECONDS)


@app.route("/vitals/<int:id>")
@login_required("nurse", "doctor", "admin")
def vitals(id):
    patient = db.query("SELECT id, name FROM patients WHERE id=%s", (id,), one=True)
    if not patient:
        return redirect("/nurse")
    values, _ = services.latest_values(id)
    shown = {INFO[k]["db"]: ("" if values is None or values[k] != values[k] else f"{values[k]:g}") for k in KEYS}
    return render_template("vitals.html", id=id, patient=patient, groups=_groups(), raw=shown, errors=[])


def _groups():
    groups = {}
    for key, name, label, unit, lo, hi, group in FEATURES:
        groups.setdefault(group, []).append({"name": name, "label": label, "unit": unit, "lo": lo, "hi": hi})
    return groups


# ---------------------------------------------------------------- PREDICT
@app.route("/predict/<int:id>", methods=["POST"])
@login_required("nurse", "doctor", "admin")
def predict(id):
    patient = db.query("SELECT id, name FROM patients WHERE id=%s", (id,), one=True)
    if not patient:
        return redirect("/")
    form_has_data = any((request.form.get(DB_COL[k]) or "").strip() for k in KEYS)
    if form_has_data:
        values, errors, raw = parse_form(request.form)
        if errors:
            return render_template("vitals.html", id=id, patient=patient, groups=_groups(), raw=raw, errors=errors), 400
    else:
        # e.g. the doctor's "Predict" button: score the patient's latest saved vitals (never zeros)
        values, _ = services.latest_values(id)
        if values is None:
            return redirect(f"/vitals/{id}")
    result, vid, hid = services.record_prediction(id, values, "manual")
    sim.seed(id, values)                       # the live simulation continues from these numbers
    return redirect(f"/result/{hid}")          # redirect so refreshing the page cannot save a duplicate


@app.route("/result/<int:hid>")
@login_required("nurse", "doctor", "admin")
def result(hid):
    row = db.query("SELECT ph.*, p.name FROM prediction_history ph JOIN patients p ON p.id = ph.patient_id "
                   "WHERE ph.id=%s", (hid,), one=True)
    if not row:
        return redirect("/")
    from ml.risk_model import BAND_COLOR, BAND_TO_CONDITION
    up, down, flags, missing = services._factors(row["top_factors"])
    m = get_model()
    return render_template(
        "result.html", id=row["patient_id"], name=row["name"], risk=round(float(row["risk_percent"]), 1),
        band=row["risk_band"], condition=BAND_TO_CONDITION[row["risk_band"]], color=BAND_COLOR[row["risk_band"]],
        causes=flags or ["No clinical warning flags"], up=up, down=down, missing=missing,
        alert=row["risk_band"] == "High", thresholds=m.thresholds, model_name=m.model_name,
        time=services._iso(row["created_at"]), back="/" + session.get("role", "nurse"),
        refresh=config.REFRESH_SECONDS)


# ---------------------------------------------------------------- DOCTOR
@app.route("/doctor")
@login_required("doctor")
def doctor():
    patients = db.query("SELECT id, name, age FROM patients ORDER BY id")
    return render_template("doctor.html", patients=patients, refresh=config.REFRESH_SECONDS)


# ---------------------------------------------------------------- 5-second helpers
@app.route("/auto_update/<int:id>")
@login_required("nurse", "doctor", "admin")
def auto_update(id):
    """Kept from your original: produce one simulated reading for this patient now."""
    p = db.query("SELECT id, age, weight FROM patients WHERE id=%s", (id,), one=True)
    if not p:
        return jsonify({"status": "no patient"}), 404
    from simulator import to_float
    values = sim.step(id, to_float(p["age"]), to_float(p["weight"]))
    services.record_prediction(id, values, "simulated")
    return jsonify({"status": "updated"})


@app.route("/auto_predict/<int:id>")
@login_required("nurse", "doctor", "admin")
def auto_predict(id):
    s = next((p for p in services.live_snapshot() if p["id"] == id), None)
    if not s or not s["has_data"]:
        return jsonify({"status": "no data"})
    return jsonify({"status": "ok", "risk": s["risk"], "band": s["band"], "condition": s["condition"],
                    "color": s["color"], "time": s["time"]})


@app.route("/auto_check")
@login_required()
def auto_check():
    crit = [p["id"] for p in services.live_snapshot() if p["critical"]]
    return jsonify({"alert": bool(crit), "critical_patients": crit})


# ---------------------------------------------------------------- start-up
_scheduler = None


def bootstrap():
    """Runs once when you start the app: check DB, load model, back-fill history, start the 5-second job."""
    global _scheduler
    db.ensure_schema()
    m = get_model()
    print(f"[start] model: {m.model_name}, bands: {m.thresholds}")
    n = services.backfill_history()
    if n:
        print(f"[start] added {n} old vitals rows to prediction_history")
    if sim.enabled:
        services.simulation_tick()             # so every patient has a reading right away
    _scheduler = BackgroundScheduler(daemon=True)
    _scheduler.add_job(services.simulation_tick, "interval", seconds=config.REFRESH_SECONDS,
                       max_instances=1, coalesce=True, id="sim_tick")
    _scheduler.start()
    print(f"[start] live simulation every {config.REFRESH_SECONDS}s: {'ON' if sim.enabled else 'OFF'}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    bootstrap()
    # use_reloader=False: the reloader would start the background job twice
    app.run(host="127.0.0.1", port=config.PORT, debug=False, use_reloader=False, threaded=True)
