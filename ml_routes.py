"""
ml_routes.py - new pages and JSON endpoints, kept in a Flask "Blueprint" so app.py stays small.

    /dashboard                       analytics page (model comparison, charts, explanations)
    /api/live                        latest risk + vitals for every patient   (screens poll this every 5 s)
    /api/patient/<id>/trend          last N readings for the vitals / risk charts
    /api/risk_distribution           how many patients are Low / Moderate / High
    /api/simulation                  GET state, POST {"enabled": true/false}
    /api/simulation/<id>/deteriorate make a simulated patient get worse (to TEST the red alert)
    /api/simulation/<id>/recover     bring the patient back to their baseline
    /reports/<file>                  the pictures made by training
"""
import json
import os

from flask import Blueprint, abort, jsonify, render_template, request, send_from_directory

import config
import db
import services
from auth import login_required
from predict import get_model
from simulator import sim

bp = Blueprint("ml", __name__)
REPORTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
IMAGES = {"confusion_matrices.png", "roc_curves.png", "feature_importance.png", "calibration.png"}


def _metrics():
    try:
        with open(os.path.join(REPORTS, "metrics.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


@bp.route("/dashboard")
@login_required()
def dashboard():
    return render_template("dashboard.html", m=_metrics(), refresh=config.REFRESH_SECONDS)


@bp.route("/reports/<path:name>")
@login_required()
def report_file(name):
    if name not in IMAGES:
        abort(404)
    return send_from_directory(REPORTS, name)


@bp.route("/api/live")
@login_required()
def api_live():
    snap = services.live_snapshot()
    th = get_model().thresholds
    return jsonify({"patients": snap, "critical": [p["id"] for p in snap if p["critical"]],
                    "simulation": sim.enabled, "refresh": config.REFRESH_SECONDS,
                    "thresholds": {"low": round(th["low"] * 100, 1), "high": round(th["high"] * 100, 1)}})


@bp.route("/api/patient/<int:pid>/trend")
@login_required()
def api_trend(pid):
    limit = max(5, min(request.args.get("limit", 60, type=int), 500))
    return jsonify({"patient_id": pid, "points": services.trend(pid, limit)})


@bp.route("/api/risk_distribution")
@login_required()
def api_risk_distribution():
    return jsonify(services.risk_distribution())


@bp.route("/api/simulation", methods=["GET", "POST"])
@login_required()
def api_simulation():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        sim.enabled = bool(data.get("enabled", not sim.enabled))
    return jsonify({"enabled": sim.enabled})


@bp.route("/api/simulation/<int:pid>/<action>", methods=["POST"])
@login_required()
def api_sim_action(pid, action):
    if not db.query("SELECT id FROM patients WHERE id=%s", (pid,), one=True):
        abort(404)
    if action == "deteriorate":
        sim.deteriorate(pid, fast=True)
    elif action == "recover":
        sim.recover(pid)
    else:
        abort(404)
    return jsonify({"ok": True, "mode": sim.mode_of(pid)})
