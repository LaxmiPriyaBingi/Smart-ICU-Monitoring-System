"""
simulator.py - a pretend bedside monitor (new file).

Your original code made every number completely random each time (heart rate could jump
from 50 to 150 and the age changed on every refresh). Real vitals change smoothly, so
this simulator works like this:

  * Each patient starts from a REAL-LOOKING combination of values taken from the
    held-out test patients of your dataset (so the values fit together, e.g. low blood pressure with high lactate-like
    scores). Patients start from the calmer part of the dataset.
  * Every 5 seconds each value drifts a little towards the patient's "target" and gets a
    small random wiggle.
  * Now and then a patient starts to DETERIORATE: the target moves to a high-risk profile
    (taken from the sickest patients in the dataset). A few minutes later the patient
    recovers. This is what produces Moderate -> High (Critical) changes and the red alert.
  * Age and weight come from the patient record in the `patients` table.

This is SIMULATED DATA for demonstration only. Replace tick() with real device input later.
"""
import os
import random
import threading

import numpy as np
import pandas as pd

import config
from ml.features import INFO, KEYS

BASE = os.path.dirname(os.path.abspath(__file__))
PROFILES_PATH = os.path.join(BASE, "models", "sim_profiles.csv")

FIXED = ("Age", "Gender", "Weight")
DECIMALS = {"SAPS-I": 0, "SOFA": 0, "GCS_lowest": 0, "HR_highest": 0, "NISysABP_lowest": 0, "NIMAP_lowest": 0,
            "Temp_highest": 1, "PaO2_last": 0, "PaCO2_last": 0, "pH_last": 2, "HCO3_last": 0, "Creatinine_last": 1,
            "BUN_last": 0, "Na_last": 0, "K_last": 1, "WBC_last": 1, "Platelets_last": 0, "HCT_last": 1,
            "Glucose_highest": 0}

P_DETERIORATE = 0.003           # chance per tick (5 s) that a stable patient starts to get worse
WIGGLE = 0.04                   # random wiggle size, as a fraction of the feature's normal spread


class _Patient:
    def __init__(self, base):
        self.base = dict(base)
        self.state = dict(base)
        self.mode = "stable"          # stable | deteriorating | recovering
        self.ticks = 0
        self.length = 0
        self.target = dict(base)
        self.fast = False             # True when someone pressed "Test alert" (ramps up in about 30-60 s)


class Simulator:
    def __init__(self):
        self.enabled = config.SIMULATION_ENABLED
        self.lock = threading.RLock()
        self.rng = np.random.default_rng()
        self.patients = {}
        self._loaded = False

    def _load(self):
        if self._loaded:
            return
        prof = pd.read_csv(PROFILES_PATH)
        self.std = {k: float(prof[k].std()) or 1.0 for k in KEYS}
        self.calm = prof[prof["risk_prob"] < 0.20][KEYS].reset_index(drop=True)
        self.sick = prof[prof["risk_prob"] >= 0.45][KEYS].reset_index(drop=True)
        if len(self.calm) < 20 or len(self.sick) < 5:         # tiny/odd datasets: fall back to quantiles
            order = prof.sort_values("risk_prob")
            self.calm = order.head(max(20, len(order) // 2))[KEYS].reset_index(drop=True)
            self.sick = order.tail(max(5, len(order) // 20))[KEYS].reset_index(drop=True)
        self._loaded = True

    def _row(self, pool):
        return {k: float(v) for k, v in pool.iloc[int(self.rng.integers(len(pool)))].items()}

    def _get(self, pid):
        self._load()
        if pid not in self.patients:
            self.patients[pid] = _Patient(self._row(self.calm))
        return self.patients[pid]

    # ---- controls -------------------------------------------------------
    def deteriorate(self, pid, fast=False):
        with self.lock:
            p = self._get(pid)
            p.mode, p.ticks, p.length, p.fast = "deteriorating", 0, int(self.rng.integers(48, 96)), fast
            p.target = self._row(self.sick)

    def recover(self, pid):
        with self.lock:
            p = self._get(pid)
            p.mode, p.ticks, p.length, p.target, p.fast = "recovering", 0, 50, dict(p.base), False

    def seed(self, pid, values):
        """Called after someone enters vitals by hand: the simulation continues from those numbers."""
        with self.lock:
            p = self._get(pid)
            for k in KEYS:
                v = values.get(k)
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    p.state[k] = float(v)
            p.base = dict(p.state)
            p.target = dict(p.state)
            p.mode, p.ticks = "stable", 0

    def forget(self, pid):
        with self.lock:
            self.patients.pop(pid, None)

    def mode_of(self, pid):
        with self.lock:
            return self.patients[pid].mode if pid in self.patients else "stable"

    # ---- one 5-second step ----------------------------------------------
    def step(self, pid, age=None, weight=None):
        with self.lock:
            p = self._get(pid)
            p.ticks += 1
            if p.mode == "stable" and self.rng.random() < P_DETERIORATE:
                self.deteriorate(pid)
            elif p.mode == "deteriorating" and p.ticks >= p.length:
                self.recover(pid)
            elif p.mode == "recovering" and p.ticks >= p.length:
                p.mode, p.ticks, p.target = "stable", 0, dict(p.base)
            alpha = {"stable": 0.10, "deteriorating": 0.16 if p.fast else 0.07, "recovering": 0.05}[p.mode]
            out = {}
            for k in KEYS:
                if k in FIXED:
                    continue
                s = p.state[k]
                s += alpha * (p.target[k] - s) + float(self.rng.normal(0, WIGGLE * self.std[k]))
                s = min(max(s, INFO[k]["lo"]), INFO[k]["hi"])
                p.state[k] = s
                out[k] = round(s, DECIMALS.get(k, 1))
            out["Gender"] = p.state["Gender"]
            out["Age"] = float(age) if age is not None and 0 <= age <= 120 else round(p.state["Age"])
            out["Weight"] = float(weight) if weight is not None and 20 <= weight <= 300 else round(p.state["Weight"], 1)
            return out


sim = Simulator()


def to_float(v):
    try:
        f = float(v)
        return None if f != f else f
    except (TypeError, ValueError):
        return None
