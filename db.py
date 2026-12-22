"""
db.py - safe MySQL access (new file).

Your original app.py used ONE global connection and cursor for everything. Flask handles
several requests at once and the background job runs in another thread, so they could
trip over each other. Here every query borrows its own connection from a small pool
and gives it back straight away.
"""
import logging

import mysql.connector
from mysql.connector import pooling

import config
from ml.features import DB_COL, KEYS

log = logging.getLogger("db")
_pool = None


def get_connection():
    """Borrow a connection from the pool (created on first use)."""
    global _pool
    if _pool is None:
        _pool = pooling.MySQLConnectionPool(
            pool_name="icu_pool", pool_size=config.DB_POOL_SIZE,
            host=config.DB_HOST, user=config.DB_USER, password=config.DB_PASSWORD,
            database=config.DB_NAME, autocommit=True)      # autocommit: every read sees fresh data
    return _pool.get_connection()


def query(sql, params=(), one=False):
    """SELECT. Returns a list of dicts (column name -> value), or one dict/None if one=True."""
    conn = get_connection()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(sql, params)
        rows = cur.fetchall()
        cur.close()
    finally:
        conn.close()
    if one:
        return rows[0] if rows else None
    return rows


def execute(sql, params=()):
    """INSERT / UPDATE / DELETE. Returns the new row id for inserts."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        last = cur.lastrowid
        cur.close()
        return last
    finally:
        conn.close()


# --------------------------------------------------------------------------
# The ONLY change to your database: one new table, prediction_history.
# Your tables users / patients / vitals are NOT altered.
# --------------------------------------------------------------------------
_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    patient_id {pid} NOT NULL,
    vitals_id {vid} NULL,
    model_name VARCHAR(60) NOT NULL,
    model_version VARCHAR(40) NOT NULL,
    risk_percent FLOAT NOT NULL,
    risk_band VARCHAR(10) NOT NULL,
    top_factors TEXT NULL,
    source VARCHAR(15) NOT NULL DEFAULT 'manual',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_ph_patient (patient_id, id),
    INDEX idx_ph_source (source, patient_id)
    {fks}
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""
_FKS = (", CONSTRAINT fk_ph_patient FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE"
        ", CONSTRAINT fk_ph_vitals FOREIGN KEY (vitals_id) REFERENCES vitals(id) ON DELETE SET NULL")


def _col_type(table, column):
    row = query("SELECT COLUMN_TYPE AS ctype FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = %s AND COLUMN_NAME = %s", (table, column), one=True)
    return (row or {}).get("ctype") or "INT"


def ensure_schema():
    """Creates prediction_history if it does not exist, and checks that `vitals` has the columns we use."""
    have = {r["cname"] for r in query("SELECT COLUMN_NAME AS cname FROM information_schema.COLUMNS "
                                      "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'vitals'")}
    need = ["id", "patient_id", "risk", "patient_condition", "created_at"] + [DB_COL[k] for k in KEYS]
    missing = [c for c in need if c not in have]
    if missing:
        raise RuntimeError(f"Table `vitals` is missing columns: {missing}. Run sql/check_vitals_columns.sql to compare.")
    pid, vid = _col_type("patients", "id"), _col_type("vitals", "id")
    try:                                                    # normal case: with foreign keys
        execute(_TABLE_SQL.format(pid=pid, vid=vid, fks=_FKS))
    except mysql.connector.Error as err:                    # unusual id types: create without foreign keys
        log.warning("Could not create foreign keys (%s). Creating prediction_history without them.", err)
        execute(_TABLE_SQL.format(pid=pid, vid=vid, fks=""))
