"""
services.py - the "business logic" that connects the model, the simulator and MySQL (new file).
Routes in app.py / ml_routes.py stay short and call these functions.
"""
import json
import logging
import math

import config
import db
from ml.features import DB_COL, INFO, KEYS
from predict import db_row_to_values, get_model, predict_risk
from simulator import sim, to_float

log = logging.getLogger("services")
VITAL_COLS = [DB_COL[k] for k in KEYS]


def _isnan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


# --------------------------------------------------------------------------
# saving
# --------------------------------------------------------------------------
def save_vitals(patient_id, values, risk, condition):
    """INSERT into your existing `vitals` table (same columns as your original code).
    Missing values are saved as NULL; if the column does not allow NULL we fall back
    to the typical (median) value instead."""
    cols = ["patient_id"] + VITAL_COLS + ["risk", "patient_condition"]
    sql = f"INSERT INTO vitals ({','.join(cols)}) VALUES ({','.join(['%s'] * len(cols))})"
    med = get_model().medians

    def params(fill):
        vals = [None if _isnan(values.get(k)) and not fill else (med[k] if _isnan(values.get(k)) else float(values[k]))
                for k in KEYS]
        return (patient_id, *vals, risk, condition)

    try:
        return db.execute(sql, params(False))
    except Exception as err:
        if "null" in str(err).lower():
            return db.execute(sql, params(True))
        raise


def save_history(patient_id, vitals_id, result, source, created_at=None):
    payload = json.dumps({"up": result["factors_up"], "down": result["factors_down"],
                          "flags": result["flags"], "missing": result["missing"]})
    cols = ["patient_id", "vitals_id", "model_name", "model_version", "risk_percent", "risk_band", "top_factors", "source"]
    vals = [patient_id, vitals_id, result["model"], config.MODEL_VERSION_LABEL, result["risk"], result["band"], payload, source]
    if created_at is not None:
        cols.append("created_at")
        vals.append(created_at)
    sql = f"INSERT INTO prediction_history ({','.join(cols)}) VALUES ({','.join(['%s'] * len(cols))})"
    return db.execute(sql, tuple(vals))


def record_prediction(patient_id, values, source):
    """Predict -> save into vitals (as before) -> save into prediction_history (new)."""
    result = predict_risk(values)
    vid = save_vitals(patient_id, values, result["risk"], result["condition"])
    hid = save_history(patient_id, vid, result, source)
    return result, vid, hid


def latest_values(patient_id):
    row = db.query("SELECT * FROM vitals WHERE patient_id=%s ORDER BY id DESC LIMIT 1", (patient_id,), one=True)
    return (db_row_to_values(row), row) if row else (None, None)


# --------------------------------------------------------------------------
# simulation tick (runs every 5 seconds from the scheduler)
# --------------------------------------------------------------------------
_tick_count = 0


def simulation_tick():
    global _tick_count
    if not sim.enabled:
        return
    patients = db.query("SELECT id, age, weight FROM patients")
    alive = {p["id"] for p in patients}
    for pid in list(sim.patients):
        if pid not in alive:
            sim.forget(pid)
    for p in patients:
        try:
            values = sim.step(p["id"], to_float(p["age"]), to_float(p["weight"]))
            record_prediction(p["id"], values, "simulated")
        except Exception:
            log.exception("simulation failed for patient %s", p["id"])
    _tick_count += 1
    if _tick_count % 60 == 0:                    # about once a minute
        prune_simulated()


def prune_simulated():
    """Keeps only the newest KEEP_SIM_ROWS simulated rows per patient so the tables do not grow forever.
    Manually entered rows are never deleted."""
    for p in db.query("SELECT id FROM patients"):
        old = db.query("SELECT id, vitals_id FROM prediction_history WHERE patient_id=%s AND source='simulated' "
                       "ORDER BY id DESC LIMIT 1000000 OFFSET %s", (p["id"], config.KEEP_SIM_ROWS))
        if not old:
            continue
        hids = [r["id"] for r in old]
        vids = [r["vitals_id"] for r in old if r["vitals_id"]]
        for i in range(0, len(hids), 500):
            chunk = hids[i:i + 500]
            db.execute(f"DELETE FROM prediction_history WHERE id IN ({','.join(['%s'] * len(chunk))})", tuple(chunk))
        for i in range(0, len(vids), 500):
            chunk = vids[i:i + 500]
            db.execute(f"DELETE FROM vitals WHERE id IN ({','.join(['%s'] * len(chunk))})", tuple(chunk))


def backfill_history(limit=2000):
    """Gives every old `vitals` row (saved before this upgrade) a prediction_history entry,
    scored by the NEW model, so charts and history are consistent. Runs at start-up."""
    rows = db.query("SELECT v.* FROM vitals v LEFT JOIN prediction_history ph ON ph.vitals_id = v.id "
                    "WHERE ph.id IS NULL ORDER BY v.id LIMIT %s", (limit,))
    for r in rows:
        try:
            res = predict_risk(db_row_to_values(r))
            save_history(r["patient_id"], r["id"], res, "existing", r.get("created_at"))
        except Exception:
            log.exception("backfill failed for vitals row %s", r.get("id"))
    return len(rows)


# --------------------------------------------------------------------------
# reading (used by the JSON API the screens poll every 5 seconds)
# --------------------------------------------------------------------------
def _iso(t):
    return t.isoformat(sep=" ", timespec="seconds") if hasattr(t, "isoformat") else (str(t) if t else None)


def _clock(t):
    return t.strftime("%H:%M:%S") if hasattr(t, "strftime") else (str(t)[-8:] if t else "")


def _factors(raw):
    try:
        d = json.loads(raw) if raw else {}
    except ValueError:
        d = {}
    return d.get("up", []), d.get("down", []), d.get("flags", []), d.get("missing", [])


def live_snapshot():
    rows = db.query(
        "SELECT p.id AS pid, p.name, p.age, ph.id AS hid, ph.vitals_id, ph.risk_percent, ph.risk_band, "
        "ph.top_factors, ph.source, ph.created_at "
        "FROM patients p LEFT JOIN prediction_history ph "
        "ON ph.id = (SELECT MAX(h2.id) FROM prediction_history h2 WHERE h2.patient_id = p.id) ORDER BY p.id")
    vids = [r["vitals_id"] for r in rows if r["vitals_id"]]
    vit = {}
    if vids:
        for v in db.query(f"SELECT * FROM vitals WHERE id IN ({','.join(['%s'] * len(vids))})", tuple(vids)):
            vit[v["id"]] = db_row_to_values(v)
    from ml.risk_model import BAND_COLOR, BAND_TO_CONDITION
    out = []
    for r in rows:
        band = r["risk_band"]
        up, down, flags, missing = _factors(r["top_factors"])
        vals = vit.get(r["vitals_id"], {})
        out.append({
            "id": r["pid"], "name": r["name"], "age": r["age"],
            "has_data": band is not None,
            "risk": round(float(r["risk_percent"]), 1) if band else None,
            "band": band, "condition": BAND_TO_CONDITION.get(band), "color": BAND_COLOR.get(band, "gray"),
            "critical": band == "High", "source": r["source"], "updated": _iso(r["created_at"]),
            "time": _clock(r["created_at"]),
            "vitals": {INFO[k]["db"]: (None if _isnan(vals.get(k)) else round(vals[k], 2)) for k in KEYS} if vals else {},
            "up": up[:3], "down": down[:2], "flags": flags, "missing": missing,
            "sim_mode": sim.mode_of(r["pid"]) if sim.enabled else "off",
        })
    return out


def trend(patient_id, limit=60):
    rows = db.query(
        "SELECT ph.id, ph.created_at, ph.risk_percent, ph.risk_band, ph.source, v.HR_highest, v.Temp_highest, "
        "v.NISysABP_lowest, v.NIMAP_lowest, v.WBC_last, v.pH_last, v.GCS_lowest "
        "FROM prediction_history ph LEFT JOIN vitals v ON v.id = ph.vitals_id "
        "WHERE ph.patient_id=%s ORDER BY ph.id DESC LIMIT %s", (patient_id, limit))
    rows.reverse()
    keep = ("HR_highest", "Temp_highest", "NISysABP_lowest", "NIMAP_lowest", "WBC_last", "pH_last", "GCS_lowest")
    return [{"time": _clock(r["created_at"]), "risk": round(float(r["risk_percent"]), 1), "band": r["risk_band"],
             "source": r["source"], **{c: (None if r[c] is None else round(float(r[c]), 2)) for c in keep}} for r in rows]


def risk_distribution():
    snap = live_snapshot()
    now = {"Low": 0, "Moderate": 0, "High": 0}
    for s in snap:
        if s["band"] in now:
            now[s["band"]] += 1
    allh = {r["risk_band"]: r["n"] for r in db.query("SELECT risk_band, COUNT(*) AS n FROM prediction_history GROUP BY risk_band")}
    bins = [0] * 10
    for r in db.query("SELECT risk_percent FROM prediction_history ORDER BY id DESC LIMIT 5000"):
        bins[min(int(float(r["risk_percent"]) // 10), 9)] += 1
    return {"current": now, "history": {b: int(allh.get(b, 0)) for b in ("Low", "Moderate", "High")},
            "histogram": {"labels": [f"{i*10}-{i*10+10}%" for i in range(10)], "counts": bins}}
