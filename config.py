"""
config.py - settings in one place (new file).
Defaults match your XAMPP setup (MySQL on localhost, user root, empty password, database icu_db).
To change a setting without editing code, set an environment variable with the same name.
"""
import os

# ---- MySQL (XAMPP defaults, same values as your original app.py) ----
DB_HOST = os.environ.get("DB_HOST", "localhost")
DB_USER = os.environ.get("DB_USER", "root")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "")
DB_NAME = os.environ.get("DB_NAME", "icu_db")
DB_POOL_SIZE = int(os.environ.get("DB_POOL_SIZE", "8"))

# ---- Flask ----
SECRET_KEY = os.environ.get("SECRET_KEY", "change-this-secret-key")   # original was "secret"
PORT = int(os.environ.get("PORT", "5000"))

# ---- Live monitor ----
REFRESH_SECONDS = 5                                   # screens refresh + simulator ticks every 5 seconds
SIMULATION_ENABLED = os.environ.get("SIMULATION_ENABLED", "1") == "1"   # fake bedside monitor on/off at start
KEEP_SIM_ROWS = int(os.environ.get("KEEP_SIM_ROWS", "720"))  # simulated rows kept per patient (720 x 5 s = 1 hour)

MODEL_VERSION_LABEL = "v1"   # stored with every saved prediction
