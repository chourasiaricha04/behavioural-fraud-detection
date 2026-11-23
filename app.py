"""
Detecting Financial Fraud through Human Behavioral Biometric Analysis
Flask server: enrollment, Demo Bank login, continuous session monitoring,
money transfers, and the fraud monitoring dashboard.
"""

import json
import os
import re
import secrets
import sqlite3
import statistics
import time
from datetime import datetime

import joblib
import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, session
from werkzeug.security import check_password_hash as _check_hash
from werkzeug.security import generate_password_hash

import behaviour as bh

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATABASE = os.path.join(DATA_DIR, "fraud_detection.db")

PHRASE = "the quick brown fox jumps over the lazy dog"
REQUIRED_SAMPLES = 5
START_BALANCE = 124560.00
TRANSFER_OTP_ABOVE = 50000   # big transfers always need an OTP

# Keystroke detector settings
# (tuned on the public CMU keystroke benchmark, 51 people - see evaluate.py)
MIN_SPREAD_FRACTION = 0.20   # each key's allowed variation is at least 20% of its average
MIN_SPREAD_MS = 10.0         # ...and at least 10 ms
DISTANCE_LIMIT = 1.75        # Scaled Manhattan distance above this is unusual -> VERIFY
SPEED_TOLERANCE = 1.5        # typing more than 50% slower/faster than usual is suspicious
ALERT_LEVEL = 1.75           # 1.75 x the limit (or more) -> ALERT

OTP_SECONDS = 120
OTP_MAX_TRIES = 3

app = Flask(__name__)


def load_secret_key():
    """A secret key kept in data/secret.key, so logins survive a server restart."""
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, "secret.key")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))
    with open(path) as f:
        return f.read().strip()


app.secret_key = load_secret_key()


@app.template_filter("inr")
def format_inr(value):
    """Indian digit grouping: 124560.5 -> 1,24,560.50"""
    value = float(value)
    sign = "-" if value < 0 else ""
    whole, frac = f"{abs(value):.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return f"{sign}{whole}.{frac}"


def now():
    return datetime.now().isoformat(timespec="seconds")


# ================================================================ database

def get_db_connection():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def add_column_if_missing(connection, table, column, definition):
    columns = [row["name"] for row in connection.execute(f"PRAGMA table_info({table})")]
    if column not in columns:
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def initialize_database():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    c = get_db_connection()

    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        created_at TEXT NOT NULL)""")

    c.execute("""CREATE TABLE IF NOT EXISTS enrollment_samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        features_json TEXT NOT NULL,
        created_at TEXT NOT NULL)""")

    # Every decision (test page, bank login, session monitor, transfer) is logged here
    c.execute("""CREATE TABLE IF NOT EXISTS login_attempts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        prediction TEXT NOT NULL,
        anomaly_score REAL NOT NULL,
        risk_score INTEGER NOT NULL,
        decision TEXT NOT NULL,
        features_json TEXT NOT NULL,
        created_at TEXT NOT NULL)""")

    # Mouse / touch pattern tasks recorded during enrollment
    c.execute("""CREATE TABLE IF NOT EXISTS pointer_samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        device TEXT NOT NULL,
        features_json TEXT NOT NULL,
        created_at TEXT NOT NULL)""")

    # Banking sessions (continuous monitoring)
    c.execute("""CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        user_id INTEGER NOT NULL,
        device TEXT,
        status TEXT NOT NULL,
        started_at TEXT NOT NULL,
        last_seen TEXT,
        last_risk INTEGER,
        last_state TEXT,
        k_match INTEGER, m_match INTEGER, t_match INTEGER)""")

    c.execute("""CREATE TABLE IF NOT EXISTS session_windows (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        user_id INTEGER NOT NULL,
        device TEXT NOT NULL,
        features_json TEXT NOT NULL,
        ratio REAL,
        state TEXT NOT NULL,
        baseline INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL)""")

    c.execute("""CREATE TABLE IF NOT EXISTS transactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        session_id TEXT,
        beneficiary TEXT NOT NULL,
        account TEXT NOT NULL,
        amount REAL NOT NULL,
        status TEXT NOT NULL,
        risk_score INTEGER,
        reasons TEXT,
        created_at TEXT NOT NULL)""")

    # Upgrades for databases made by earlier versions
    add_column_if_missing(c, "users", "password_hash", "TEXT")
    add_column_if_missing(c, "login_attempts", "source", "TEXT DEFAULT 'verify'")
    add_column_if_missing(c, "login_attempts", "k_match", "INTEGER")
    add_column_if_missing(c, "login_attempts", "m_match", "INTEGER")
    add_column_if_missing(c, "login_attempts", "t_match", "INTEGER")
    add_column_if_missing(c, "login_attempts", "session_id", "TEXT")

    c.commit()
    c.close()


def check_password_hash(stored_hash, password):
    """Returns False instead of crashing if a stored hash cannot be checked."""
    try:
        return _check_hash(stored_hash, password)
    except Exception as error:
        app.logger.warning("Password check failed: %s", error)
        return False


def hash_password(password):
    return generate_password_hash(password, method="pbkdf2:sha256")


def get_user(connection, username):
    return connection.execute(
        "SELECT id, username, password_hash FROM users WHERE username = ?", (username,)
    ).fetchone()


def get_samples(connection, user_id):
    """Keystroke enrollment samples with per-key timings (older formats ignored)."""
    rows = connection.execute(
        "SELECT features_json FROM enrollment_samples WHERE user_id = ? ORDER BY id", (user_id,)
    ).fetchall()
    samples = [json.loads(r["features_json"]) for r in rows]
    return [s for s in samples if "vector" in s]


def count_samples(connection, user_id):
    return len(get_samples(connection, user_id))


def pointer_samples(connection, user_id, device):
    rows = connection.execute(
        "SELECT features_json FROM pointer_samples WHERE user_id = ? AND device = ? ORDER BY id",
        (user_id, device)
    ).fetchall()
    return [json.loads(r["features_json"]) for r in rows]


def model_path_for(username):
    return os.path.join(MODELS_DIR, username + "_fraud_model.pkl")


def pointer_model_path(username, device):
    return os.path.join(MODELS_DIR, f"{username}_{device}_model.pkl")


def profile_status(connection, user):
    return {
        "sample_count": count_samples(connection, user["id"]),
        "model_ready": os.path.exists(model_path_for(user["username"])),
        "mouse_samples": len(pointer_samples(connection, user["id"], "mouse")),
        "touch_samples": len(pointer_samples(connection, user["id"], "touch")),
        "mouse_ready": os.path.exists(pointer_model_path(user["username"], "mouse")),
        "touch_ready": os.path.exists(pointer_model_path(user["username"], "touch")),
    }


# ================================================================ keystroke features + model

def calculate_features(events):
    dwell_times = [e["up"] - e["down"] for e in events]
    flight_times = [events[i + 1]["down"] - events[i]["up"] for i in range(len(events) - 1)]
    total_duration = events[-1]["up"] - events[0]["down"]
    if total_duration <= 0:
        raise ValueError("Invalid typing duration.")
    return {
        "dwell_mean": round(statistics.mean(dwell_times), 2),
        "dwell_std": round(statistics.pstdev(dwell_times), 2),
        "dwell_median": round(statistics.median(dwell_times), 2),
        "flight_mean": round(statistics.mean(flight_times), 2),
        "flight_std": round(statistics.pstdev(flight_times), 2),
        "flight_median": round(statistics.median(flight_times), 2),
        "typing_duration": round(total_duration, 2),
        "characters_per_minute": round(len(PHRASE) * 60000 / total_duration, 2),
    }


def timing_vector(events):
    """43 dwell times (how long each key is held) + 42 flight times
    (gap between releasing one key and pressing the next)."""
    dwell = [e["up"] - e["down"] for e in events]
    flight = [events[i + 1]["down"] - events[i]["up"] for i in range(len(events) - 1)]
    return [round(v, 2) for v in dwell + flight]


def validate_typing(data):
    """Checks the typed phrase and key timings. Returns (features, error)."""
    typed_text = data.get("typed_text", "")
    events = data.get("events", [])

    if typed_text != PHRASE:
        return None, "The phrase does not match. Please type it exactly."
    if not isinstance(events, list) or len(events) != len(PHRASE):
        return None, "Typing capture is incomplete. Reset and try again."
    if "".join(str(e.get("key", "")) for e in events) != PHRASE:
        return None, "Captured keys do not match the phrase. Reset and try again."

    try:
        clean = []
        for e in events:
            down, up = float(e["down"]), float(e["up"])
            if not np.isfinite(down) or not np.isfinite(up) or down < 0 or up <= down or up - down > 5000:
                raise ValueError("Invalid key timing.")
            clean.append({"down": down, "up": up})
        features = calculate_features(clean)
        features["vector"] = timing_vector(clean)
    except (KeyError, TypeError, ValueError):
        return None, "Invalid timing data. Please reset and try again."
    return features, None


def fit_profile(vectors):
    """Learns the user's normal value and normal variation for every key."""
    X = np.array(vectors, dtype=float)
    mean = X.mean(axis=0)
    spread = np.abs(X - mean).mean(axis=0)
    spread = np.maximum(spread, np.maximum(MIN_SPREAD_FRACTION * np.abs(mean), MIN_SPREAD_MS))
    return mean, spread


def distance(vector, mean, spread):
    """Scaled Manhattan distance (Killourhy & Maxion, 2009)."""
    return float(np.mean(np.abs(np.array(vector, dtype=float) - mean) / spread))


def train_user_model(connection, user_id, username):
    samples = get_samples(connection, user_id)
    mean, spread = fit_profile([s["vector"] for s in samples])
    joblib.dump({
        "username": username,
        "method": "scaled_manhattan",
        "mean": mean,
        "spread": spread,
        "threshold": DISTANCE_LIMIT,
        "usual_duration": float(np.median([s["typing_duration"] for s in samples])),
        "samples_used": len(samples),
        "trained_at": now(),
    }, model_path_for(username))


def train_pointer_model(connection, user, device):
    samples = pointer_samples(connection, user["id"], device)
    profile = bh.fit_named_profile(samples, bh.POINTER_FEATURES[device], bh.POINTER_MIN_SPREAD)
    profile.update({"username": user["username"], "device": device, "trained_at": now()})
    joblib.dump(profile, pointer_model_path(user["username"], device))


def keystroke_ratio(profile, features):
    """Returns (ratio, reasons, speed_change). ratio <= 1 = normal."""
    rhythm_ratio = distance(features["vector"], profile["mean"], profile["spread"]) / DISTANCE_LIMIT
    speed_change = features["typing_duration"] / profile["usual_duration"]
    speed_ratio = abs(np.log(speed_change)) / np.log(SPEED_TOLERANCE)
    reasons = []
    if rhythm_ratio > 1:
        reasons.append(f"Key-by-key typing rhythm differs from the profile ({rhythm_ratio:.1f}x the normal limit).")
    if speed_ratio > 1:
        direction = "slower" if speed_change > 1 else "faster"
        reasons.append(f"Typing was {abs(speed_change - 1) * 100:.0f}% {direction} than usual.")
    return max(rhythm_ratio, speed_ratio), reasons, speed_change, rhythm_ratio


def decide(ratio):
    """One combined ratio -> risk score 0-100 and ALLOW / VERIFY / ALERT."""
    risk_score = int(np.clip(round(ratio * 40), 0, 100))
    if ratio <= 1:
        return risk_score, "ALLOW", "Behaviour matches the learned profile."
    if ratio <= ALERT_LEVEL:
        return risk_score, "VERIFY", "Unusual behaviour. Additional verification (OTP) required."
    return risk_score, "ALERT", "Behaviour is very different from the profile. Possible account takeover."


def evaluate(profile, features):
    """Keystroke-only check (used by the test page and evaluate.py)."""
    ratio, reasons, speed_change, rhythm_ratio = keystroke_ratio(profile, features)
    risk_score, decision, message = decide(ratio)
    if not reasons:
        reasons.append("Typing rhythm and speed are within this user's normal range.")
    return {
        "prediction": "normal" if decision == "ALLOW" else "anomaly",
        "anomaly_score": round(ratio, 3),
        "rhythm_ratio": round(rhythm_ratio, 3),
        "speed_change_percent": round((speed_change - 1) * 100, 1),
        "risk_score": risk_score,
        "decision": decision,
        "message": message,
        "reasons": reasons,
        "k_match": bh.match_percent(ratio),
    }


def log_attempt(user_id, result, details, source, session_id=None):
    c = get_db_connection()
    c.execute(
        """INSERT INTO login_attempts
           (user_id, prediction, anomaly_score, risk_score, decision, features_json, created_at,
            source, k_match, m_match, t_match, session_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (user_id, result["prediction"], result["anomaly_score"], result["risk_score"], result["decision"],
         json.dumps({**details, "reasons": result["reasons"]}), now(), source,
         result.get("k_match"), result.get("m_match"), result.get("t_match"), session_id)
    )
    c.commit()
    c.close()


# ================================================================ error handling

@app.errorhandler(Exception)
def handle_error(error):
    """Show the real error message instead of a blank 500 page."""
    from werkzeug.exceptions import HTTPException
    if isinstance(error, HTTPException):
        return error
    app.logger.exception("Server error")
    if request.path.startswith("/api/"):
        return jsonify({"error": f"Server error: {type(error).__name__}: {error}"}), 500
    return f"<h2>Server error</h2><pre>{type(error).__name__}: {error}</pre>", 500


# ================================================================ enrollment pages

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/enroll")
def enroll_page():
    return render_template("enroll.html", phrase=PHRASE)


@app.route("/api/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or {}
    username = data.get("username", "").strip().lower()
    password = data.get("password", "")

    if not re.fullmatch(r"[a-z0-9_]{3,20}", username):
        return jsonify({"error": "Use 3–20 characters: letters, numbers or underscores."}), 400

    c = get_db_connection()
    user = get_user(c, username)

    if user is None:
        if len(password) < 4:
            c.close()
            return jsonify({"error": "Choose a demo password (at least 4 characters)."}), 400
        c.execute("INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                  (username, hash_password(password), now()))
        c.commit()
        user = get_user(c, username)
        message = "User registered successfully."
    elif user["password_hash"] is None:
        if len(password) < 4:
            c.close()
            return jsonify({"error": "This user has no password yet. Enter a demo password (at least 4 characters) to set it."}), 400
        c.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(password), user["id"]))
        c.commit()
        message = "Existing user loaded and password set."
    else:
        if not check_password_hash(user["password_hash"], password):
            c.close()
            return jsonify({"error": "Wrong password for this user."}), 401
        message = "Existing user profile loaded."

    status = profile_status(c, user)
    c.close()
    return jsonify({"message": message, "username": username, **status})


@app.route("/api/enroll", methods=["POST"])
def enroll():
    data = request.get_json(silent=True) or {}
    username = data.get("username", "").strip().lower()

    features, error = validate_typing(data)
    if error:
        return jsonify({"error": error}), 400

    c = get_db_connection()
    user = get_user(c, username)
    if user is None:
        c.close()
        return jsonify({"error": "Please register first."}), 404

    c.execute("INSERT INTO enrollment_samples (user_id, features_json, created_at) VALUES (?, ?, ?)",
              (user["id"], json.dumps(features), now()))
    c.commit()
    sample_count = count_samples(c, user["id"])
    model_ready = False
    if sample_count >= REQUIRED_SAMPLES:
        train_user_model(c, user["id"], username)
        model_ready = True
    c.close()

    return jsonify({
        "message": "Typing sample saved successfully.",
        "sample_count": sample_count,
        "model_ready": model_ready,
        "features": {k: v for k, v in features.items() if k != "vector"},
    })


@app.route("/api/enroll_pointer", methods=["POST"])
def enroll_pointer():
    """Saves one mouse / touch pattern task; trains the profile after 3."""
    data = request.get_json(silent=True) or {}
    username = data.get("username", "").strip().lower()

    device, features, error = bh.pointer_task_features(data.get("task") or {})
    if error:
        return jsonify({"error": error}), 400

    c = get_db_connection()
    user = get_user(c, username)
    if user is None:
        c.close()
        return jsonify({"error": "Please register first."}), 404

    c.execute("INSERT INTO pointer_samples (user_id, device, features_json, created_at) VALUES (?, ?, ?, ?)",
              (user["id"], device, json.dumps(features), now()))
    c.commit()
    count = len(pointer_samples(c, user["id"], device))
    ready = False
    if count >= bh.POINTER_SAMPLES:
        train_pointer_model(c, user, device)
        ready = True
    c.close()

    return jsonify({"message": f"{device.title()} pattern saved.", "device": device,
                    "count": count, "ready": ready, "features": features})


@app.route("/api/verify", methods=["POST"])
def verify_user():
    """Keystroke test on the enrollment page."""
    data = request.get_json(silent=True) or {}
    username = data.get("username", "").strip().lower()

    features, error = validate_typing(data)
    if error:
        return jsonify({"error": error}), 400
    if not os.path.exists(model_path_for(username)):
        return jsonify({"error": "No typing profile yet. Complete 5 enrollment samples first."}), 404
    profile = joblib.load(model_path_for(username))
    if profile.get("method") != "scaled_manhattan":
        return jsonify({"error": "Old model format. Click 'Start over' and enroll again."}), 400

    result = evaluate(profile, features)
    c = get_db_connection()
    user = get_user(c, username)
    c.close()
    summary = {k: v for k, v in features.items() if k != "vector"}
    if user is not None:
        log_attempt(user["id"], result, {**summary, "speed_change_percent": result["speed_change_percent"]}, "verify")
    return jsonify({"username": username, **result, "features": summary})


@app.route("/api/reset_profile", methods=["POST"])
def reset_profile():
    """Deletes a user's typing + mouse/touch samples and models so they can enroll again."""
    data = request.get_json(silent=True) or {}
    username = data.get("username", "").strip().lower()

    c = get_db_connection()
    user = get_user(c, username)
    if user is None:
        c.close()
        return jsonify({"error": "User not found."}), 404
    c.execute("DELETE FROM enrollment_samples WHERE user_id = ?", (user["id"],))
    c.execute("DELETE FROM pointer_samples WHERE user_id = ?", (user["id"],))
    c.execute("DELETE FROM session_windows WHERE user_id = ?", (user["id"],))
    c.commit()
    c.close()
    for path in (model_path_for(username), pointer_model_path(username, "mouse"), pointer_model_path(username, "touch")):
        if os.path.exists(path):
            os.remove(path)
    return jsonify({"message": "Behaviour profile deleted. Please enroll again.", "sample_count": 0})


# ================================================================ Demo Bank login

def new_otp(kind, **extra):
    code = f"{secrets.randbelow(1_000_000):06d}"
    session[kind] = {"code": code, "expires": time.time() + OTP_SECONDS, "tries": 0, **extra}
    return code


def check_otp(kind, code):
    """Returns (pending_data, error_message, http_status)."""
    pending = session.get(kind)
    if not pending or time.time() > pending["expires"]:
        session.pop(kind, None)
        return None, "Code expired. Please start again.", 400
    if str(code).strip() != pending["code"]:
        pending["tries"] += 1
        if pending["tries"] >= OTP_MAX_TRIES:
            session.pop(kind, None)
            return None, "Too many wrong codes. Blocked.", 403
        session[kind] = pending
        return None, f"Wrong code. {OTP_MAX_TRIES - pending['tries']} tries left.", 400
    session.pop(kind, None)
    return pending, None, 200


def start_bank_session(user_id, username, device):
    sid = secrets.token_hex(12)
    c = get_db_connection()
    c.execute("""INSERT INTO sessions (id, user_id, device, status, started_at, last_seen, last_state)
                 VALUES (?, ?, ?, 'active', ?, ?, 'learning')""", (sid, user_id, device, now(), now()))
    c.commit()
    c.close()
    session["user"] = username
    session["user_id"] = user_id
    session["sid"] = sid
    session["device"] = device


@app.route("/login")
def login_page():
    return render_template("login.html", phrase=PHRASE)


@app.route("/api/login", methods=["POST"])
def login():
    """Password -> behaviour check (keyboard + mouse or touch) -> ALLOW / OTP / block."""
    data = request.get_json(silent=True) or {}
    username = data.get("username", "").strip().lower()
    password = data.get("password", "")

    c = get_db_connection()
    user = get_user(c, username)
    c.close()
    if user is None or user["password_hash"] is None or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Incorrect username or password."}), 401

    ratios = {"keyboard": None, "mouse": None, "touch": None}
    reasons, details = [], {}

    # Keyboard (skipped on phones, where the on-screen keyboard hides key timings)
    if data.get("typed_text"):
        features, error = validate_typing(data)
        if error:
            return jsonify({"error": error}), 400
        if os.path.exists(model_path_for(username)):
            profile = joblib.load(model_path_for(username))
            if profile.get("method") == "scaled_manhattan":
                k_ratio, k_reasons, speed_change, _ = keystroke_ratio(profile, features)
                ratios["keyboard"] = k_ratio
                reasons += k_reasons
                details["speed_change_percent"] = round((speed_change - 1) * 100, 1)
                details.update({k: v for k, v in features.items() if k != "vector"})

    # Mouse or touch pattern task
    device = "mouse"
    if data.get("task"):
        device, p_features, error = bh.pointer_task_features(data["task"])
        if error:
            return jsonify({"error": error}), 400
        path = pointer_model_path(username, device)
        if os.path.exists(path):
            p_ratio, p_reasons = bh.compare_to_profile(p_features, joblib.load(path), bh.POINTER_LIMIT)
            ratios[device] = p_ratio
            if p_ratio is not None and p_ratio > 1:
                reasons.append(f"{device.title()} behaviour differs from the profile ({p_ratio:.1f}x the normal limit)"
                               + (": " + ", ".join(p_reasons) if p_reasons else "") + ".")

    combined = bh.combine(ratios)
    if combined is None:
        return jsonify({"error": "No behaviour profile to check against. Enroll typing (5 samples) "
                                 "or the mouse/touch pattern (3 rounds) first."}), 404

    risk_score, decision, message = decide(combined)
    # Averaging must not hide a clear mismatch: if ANY signal is outside the
    # user's normal range, the login needs at least an OTP.
    worst = max(v for v in ratios.values() if v is not None)
    if decision == "ALLOW" and worst > 1:
        decision, risk_score = "VERIFY", max(risk_score, 41)
        message = "One behaviour signal does not match. Additional verification (OTP) required."
    if not reasons:
        reasons.append("Typing and pointer behaviour are within this user's normal range.")
    result = {
        "prediction": "normal" if decision == "ALLOW" else "anomaly",
        "anomaly_score": round(combined, 3),
        "risk_score": risk_score,
        "decision": decision,
        "message": message,
        "reasons": reasons,
        "k_match": bh.match_percent(ratios["keyboard"]),
        "m_match": bh.match_percent(ratios["mouse"]),
        "t_match": bh.match_percent(ratios["touch"]),
        "signals_used": [k for k, v in ratios.items() if v is not None],
    }
    log_attempt(user["id"], result, details, "login")

    for key in ("user", "user_id", "sid", "pending_login", "unlock_otp", "transfer_otp"):
        session.pop(key, None)

    if decision == "ALLOW":
        start_bank_session(user["id"], username, device)
        return jsonify({**result, "next": "/account"})
    if decision == "VERIFY":
        code = new_otp("pending_login", username=username, user_id=user["id"], device=device)
        # A real bank would send this by SMS. The demo shows it on screen.
        return jsonify({**result, "next": "otp", "demo_otp": code})
    return jsonify({**result, "next": "blocked"})


@app.route("/api/login/otp", methods=["POST"])
def login_otp():
    data = request.get_json(silent=True) or {}
    pending, error, status = check_otp("pending_login", data.get("code", ""))
    if error:
        return jsonify({"error": error}), status
    start_bank_session(pending["user_id"], pending["username"], pending["device"])
    return jsonify({"next": "/account"})


def current_bank_session():
    """Returns the active session row, or None."""
    if "sid" not in session:
        return None
    c = get_db_connection()
    row = c.execute("SELECT * FROM sessions WHERE id = ?", (session["sid"],)).fetchone()
    c.close()
    return row


def balance_and_transactions(user_id):
    c = get_db_connection()
    rows = c.execute("SELECT * FROM transactions WHERE user_id = ? ORDER BY id DESC LIMIT 8", (user_id,)).fetchall()
    sent = c.execute("SELECT COALESCE(SUM(amount), 0) AS s FROM transactions WHERE user_id = ? AND status = 'COMPLETED'",
                     (user_id,)).fetchone()["s"]
    c.close()
    return START_BALANCE - sent, rows


@app.route("/account")
def account():
    bank = current_bank_session()
    if bank is None or bank["status"] == "ended":
        return redirect("/login")
    balance, rows = balance_and_transactions(session["user_id"])
    return render_template("account.html", username=session["user"], balance=balance, transactions=rows)


@app.route("/transfer")
def transfer_page():
    bank = current_bank_session()
    if bank is None or bank["status"] == "ended":
        return redirect("/login")
    balance, _ = balance_and_transactions(session["user_id"])
    return render_template("transfer.html", username=session["user"], balance=balance)


@app.route("/logout")
def logout():
    if "sid" in session:
        c = get_db_connection()
        c.execute("UPDATE sessions SET status = 'ended', last_seen = ? WHERE id = ?", (now(), session["sid"]))
        c.commit()
        c.close()
    session.clear()
    return redirect("/login")


# ================================================================ continuous session monitoring

def window_baseline(connection, user_id, device):
    rows = connection.execute(
        """SELECT features_json FROM session_windows
           WHERE user_id = ? AND device = ? AND baseline = 1 ORDER BY id DESC LIMIT ?""",
        (user_id, device, bh.BASELINE_MAX_WINDOWS)
    ).fetchall()
    return [json.loads(r["features_json"]) for r in rows]


def lock_session(sid, user_id, result, details):
    c = get_db_connection()
    c.execute("UPDATE sessions SET status = 'locked' WHERE id = ?", (sid,))
    c.commit()
    c.close()
    log_attempt(user_id, result, details, "session", sid)


@app.route("/api/session/window", methods=["POST"])
def session_window():
    """Receives ~10 s of mouse / touch / keyboard use and compares it with the user's normal sessions."""
    bank = current_bank_session()
    if bank is None or bank["status"] == "ended":
        return jsonify({"error": "Not logged in.", "state": "ended"}), 401
    if bank["status"] == "locked":
        return jsonify({"state": "locked"})

    device, features = bh.session_window_features(request.get_json(silent=True) or {})
    if features is None:
        return jsonify({"state": bank["last_state"] or "learning", "note": "Not enough activity in this window."})

    user_id, sid = session["user_id"], session["sid"]
    c = get_db_connection()
    baseline_windows = window_baseline(c, user_id, device)

    ratios = {"keyboard": None, "mouse": None, "touch": None}
    reasons = []
    learning = len(baseline_windows) < bh.BASELINE_MIN_WINDOWS
    if not learning:
        pointer_names = bh.POINTER_WINDOW_FEATURES[device]
        pointer_base = bh.fit_window_baseline(baseline_windows, pointer_names)
        if pointer_base:
            limit = bh.personal_window_limit(baseline_windows, pointer_names)
            ratios[device], p_reasons = bh.compare_to_profile(features, pointer_base, limit)
            if ratios[device] is not None and ratios[device] > 1:
                reasons.append(f"{device.title()} use changed during the session"
                               + (": " + ", ".join(p_reasons) if p_reasons else "") + ".")
        key_base = bh.fit_window_baseline(baseline_windows, bh.KEY_WINDOW_FEATURES)
        if key_base:
            limit = bh.personal_window_limit(baseline_windows, bh.KEY_WINDOW_FEATURES)
            ratios["keyboard"], k_reasons = bh.compare_to_profile(features, key_base, limit)
            if ratios["keyboard"] is not None and ratios["keyboard"] > 1:
                reasons.append("Typing changed during the session"
                               + (": " + ", ".join(k_reasons) if k_reasons else "") + ".")

    combined = bh.combine(ratios)
    if learning or combined is None:
        c.execute("""INSERT INTO session_windows (session_id, user_id, device, features_json, ratio, state, baseline, created_at)
                     VALUES (?, ?, ?, ?, NULL, 'learning', 1, ?)""", (sid, user_id, device, json.dumps(features), now()))
        c.execute("UPDATE sessions SET last_seen = ?, last_state = 'learning', device = ? WHERE id = ?", (now(), device, sid))
        c.commit()
        c.close()
        return jsonify({"state": "learning", "learned": min(len(baseline_windows) + 1, bh.BASELINE_MIN_WINDOWS),
                        "needed": bh.BASELINE_MIN_WINDOWS})

    # Smooth over the last two windows so one odd window does not lock the session
    previous = c.execute("SELECT ratio FROM session_windows WHERE session_id = ? AND ratio IS NOT NULL ORDER BY id DESC LIMIT 1",
                         (sid,)).fetchone()
    smoothed = combined if previous is None else (combined + previous["ratio"]) / 2
    risk_score, decision, message = decide(smoothed)
    # Unusual for 3 windows in a row (~30 s) = a lasting change of person -> lock
    if decision == "VERIFY":
        recent = [r["state"] for r in c.execute(
            "SELECT state FROM session_windows WHERE session_id = ? ORDER BY id DESC LIMIT 2", (sid,)).fetchall()]
        if len(recent) == 2 and all(s == "unusual" for s in recent):
            decision = "ALERT"
            risk_score = max(risk_score, 71)
            message = "Behaviour stayed unusual for 30 seconds. Possible account takeover."
            reasons.append("Unusual behaviour continued for 3 checks in a row.")
    state = {"ALLOW": "normal", "VERIFY": "unusual", "ALERT": "locked"}[decision]

    c.execute("""INSERT INTO session_windows (session_id, user_id, device, features_json, ratio, state, baseline, created_at)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
              (sid, user_id, device, json.dumps(features), combined, state,
               1 if combined <= bh.BASELINE_ADD_BELOW and bank["last_state"] != "unusual" else 0, now()))
    matches = {"k_match": bh.match_percent(ratios["keyboard"]), "m_match": bh.match_percent(ratios["mouse"]),
               "t_match": bh.match_percent(ratios["touch"])}
    c.execute("""UPDATE sessions SET last_seen = ?, last_risk = ?, last_state = ?, device = ?,
                 k_match = ?, m_match = ?, t_match = ? WHERE id = ?""",
              (now(), risk_score, state, device, matches["k_match"], matches["m_match"], matches["t_match"], sid))
    c.commit()
    c.close()

    result = {"prediction": "normal" if decision == "ALLOW" else "anomaly", "anomaly_score": round(smoothed, 3),
              "risk_score": risk_score, "decision": decision, "message": message,
              "reasons": reasons or ["Behaviour within this user's normal range."], **matches}

    if decision == "ALERT":
        lock_session(sid, user_id, result, {"device": device})
        code = new_otp("unlock_otp")
        return jsonify({**result, "state": "locked", "demo_otp": code})
    if decision == "VERIFY" and bank["last_state"] != "unusual":
        log_attempt(user_id, result, {"device": device}, "session", sid)
    return jsonify({**result, "state": state})


@app.route("/api/session/unlock", methods=["POST"])
def session_unlock():
    bank = current_bank_session()
    if bank is None:
        return jsonify({"error": "Not logged in."}), 401
    pending, error, status = check_otp("unlock_otp", (request.get_json(silent=True) or {}).get("code", ""))
    if error:
        if status == 403:
            c = get_db_connection()
            c.execute("UPDATE sessions SET status = 'ended' WHERE id = ?", (session["sid"],))
            c.commit()
            c.close()
            session.clear()
            return jsonify({"error": "Too many wrong codes. You have been logged out.", "next": "/login"}), 403
        return jsonify({"error": error}), status
    c = get_db_connection()
    c.execute("UPDATE sessions SET status = 'active', last_state = 'normal' WHERE id = ?", (session["sid"],))
    # Restart smoothing after the user has proved who they are
    c.execute("UPDATE session_windows SET ratio = NULL WHERE session_id = ?", (session["sid"],))
    c.commit()
    c.close()
    return jsonify({"state": "normal"})


@app.route("/api/session/status")
def session_status():
    bank = current_bank_session()
    if bank is None:
        return jsonify({"state": "ended"}), 401
    payload = {"state": "locked" if bank["status"] == "locked" else (bank["last_state"] or "learning"),
               "risk_score": bank["last_risk"], "k_match": bank["k_match"],
               "m_match": bank["m_match"], "t_match": bank["t_match"]}
    if bank["status"] == "locked":
        pending = session.get("unlock_otp")
        payload["demo_otp"] = pending["code"] if pending else new_otp("unlock_otp")
    return jsonify(payload)


# ================================================================ money transfers

@app.route("/api/transfer", methods=["POST"])
def transfer():
    bank = current_bank_session()
    if bank is None or bank["status"] == "ended":
        return jsonify({"error": "Not logged in."}), 401

    data = request.get_json(silent=True) or {}
    beneficiary = str(data.get("beneficiary", "")).strip()[:40]
    account_no = re.sub(r"\D", "", str(data.get("account", "")))[:18]
    try:
        amount = round(float(data.get("amount", 0)), 2)
    except (TypeError, ValueError):
        amount = 0
    if not beneficiary or len(account_no) < 6 or amount <= 0:
        return jsonify({"error": "Enter a beneficiary name, an account number (6+ digits) and an amount."}), 400

    balance, _ = balance_and_transactions(session["user_id"])
    if amount > balance:
        return jsonify({"error": "Insufficient demo balance."}), 400

    reasons = []
    if bank["status"] == "locked":
        decision, risk = "ALERT", 100
        reasons.append("Session is locked because behaviour changed.")
    else:
        risk = bank["last_risk"] or 0
        state = bank["last_state"] or "learning"
        _, decision, _ = decide(risk / 40)
        if state == "unusual":
            reasons.append("Recent behaviour in this session is unusual.")
        if state == "learning":
            reasons.append("Session behaviour baseline is still being learned.")
        if amount > TRANSFER_OTP_ABOVE and decision == "ALLOW":
            decision = "VERIFY"
            reasons.append(f"Amount above ₹{format_inr(TRANSFER_OTP_ABOVE)[:-3]} always needs an OTP.")
    if not reasons:
        reasons.append("Behaviour in this session matches the account holder.")

    status = {"ALLOW": "COMPLETED", "VERIFY": "PENDING_OTP", "ALERT": "BLOCKED"}[decision]
    c = get_db_connection()
    cur = c.execute("""INSERT INTO transactions (user_id, session_id, beneficiary, account, amount, status, risk_score, reasons, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (session["user_id"], session["sid"], beneficiary, account_no, amount, status, risk, json.dumps(reasons), now()))
    tx_id = cur.lastrowid
    c.commit()
    c.close()

    result = {"decision": decision, "risk_score": risk, "reasons": reasons, "transaction_id": tx_id}
    if decision == "ALERT":
        log_attempt(session["user_id"], {"prediction": "anomaly", "anomaly_score": risk / 40, "risk_score": risk,
                                         "decision": "ALERT", "reasons": ["Transfer blocked: " + reasons[0]]},
                    {"amount": amount}, "transfer", session["sid"])
        return jsonify({**result, "message": "Transfer blocked and reported as possible fraud."})
    if decision == "VERIFY":
        code = new_otp("transfer_otp", tx_id=tx_id)
        return jsonify({**result, "message": "Confirm this transfer with the one-time code.", "demo_otp": code})
    return jsonify({**result, "message": f"₹{format_inr(amount)} sent to {beneficiary}."})


@app.route("/api/transfer/otp", methods=["POST"])
def transfer_otp():
    pending, error, status = check_otp("transfer_otp", (request.get_json(silent=True) or {}).get("code", ""))
    if error:
        return jsonify({"error": error}), status
    c = get_db_connection()
    c.execute("UPDATE transactions SET status = 'COMPLETED' WHERE id = ? AND user_id = ?", (pending["tx_id"], session.get("user_id")))
    c.commit()
    c.close()
    return jsonify({"message": "Transfer confirmed and sent."})


# ================================================================ dashboard

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/dashboard")
def dashboard_data():
    username = request.args.get("username", "").strip().lower()
    c = get_db_connection()
    where, params = "", ()
    if username:
        where, params = " WHERE u.username = ?", (username,)

    attempts = []
    for row in c.execute(f"""SELECT a.*, u.username FROM login_attempts a JOIN users u ON u.id = a.user_id
                              {where} ORDER BY a.id DESC LIMIT 50""", params).fetchall():
        details = json.loads(row["features_json"])
        attempts.append({
            "id": row["id"], "username": row["username"], "prediction": row["prediction"],
            "risk_score": row["risk_score"], "decision": row["decision"], "created_at": row["created_at"],
            "source": row["source"] or "verify",
            "speed_change_percent": details.get("speed_change_percent"),
            "reasons": details.get("reasons", []),
            "k_match": row["k_match"], "m_match": row["m_match"], "t_match": row["t_match"],
        })
    attempts.reverse()

    counts = {r["decision"]: r["total"] for r in c.execute(
        f"SELECT decision, COUNT(*) AS total FROM login_attempts a JOIN users u ON u.id = a.user_id{where} GROUP BY decision",
        params).fetchall()}

    users = []
    for u in c.execute("SELECT id, username FROM users ORDER BY username").fetchall():
        stats = c.execute("""SELECT COUNT(*) AS attempts, SUM(CASE WHEN decision = 'ALERT' THEN 1 ELSE 0 END) AS alerts
                             FROM login_attempts WHERE user_id = ?""", (u["id"],)).fetchone()
        status = profile_status(c, u)
        users.append({"username": u["username"], "samples": status["sample_count"],
                      "model_ready": status["model_ready"], "mouse_ready": status["mouse_ready"],
                      "touch_ready": status["touch_ready"], "attempts": stats["attempts"], "alerts": stats["alerts"] or 0})

    sessions = [dict(r) for r in c.execute(
        f"""SELECT s.id, u.username, s.device, s.status, s.started_at, s.last_seen, s.last_risk, s.last_state,
                   s.k_match, s.m_match, s.t_match,
                   (SELECT COUNT(*) FROM session_windows w WHERE w.session_id = s.id) AS windows
            FROM sessions s JOIN users u ON u.id = s.user_id {where} ORDER BY s.started_at DESC LIMIT 10""",
        params).fetchall()]

    transactions = [dict(r) for r in c.execute(
        f"""SELECT t.id, u.username, t.beneficiary, t.amount, t.status, t.risk_score, t.reasons, t.created_at
            FROM transactions t JOIN users u ON u.id = t.user_id {where} ORDER BY t.id DESC LIMIT 15""",
        params).fetchall()]
    for t in transactions:
        t["reasons"] = json.loads(t["reasons"] or "[]")
    c.close()

    total = sum(counts.values())
    return jsonify({
        "totals": {"attempts": total, "allow": counts.get("ALLOW", 0), "verify": counts.get("VERIFY", 0),
                   "alert": counts.get("ALERT", 0),
                   "flag_rate": round((total - counts.get("ALLOW", 0)) / total * 100, 1) if total else 0},
        "attempts": attempts, "users": users, "sessions": sessions, "transactions": transactions,
    })


@app.route("/api/status")
def status():
    username = request.args.get("username", "").strip().lower()
    c = get_db_connection()
    result = {
        "status": "running",
        "registered_users": c.execute("SELECT COUNT(*) AS t FROM users").fetchone()["t"],
        "enrollment_samples": c.execute("SELECT COUNT(*) AS t FROM enrollment_samples").fetchone()["t"],
        "login_attempts": c.execute("SELECT COUNT(*) AS t FROM login_attempts").fetchone()["t"],
    }
    if username:
        user = get_user(c, username)
        if user is not None:
            s = profile_status(c, user)
            result.update({"user_samples": s["sample_count"], "model_ready": s["model_ready"],
                           "mouse_patterns": s["mouse_samples"], "touch_patterns": s["touch_samples"]})
    c.close()
    return jsonify(result)


# Create / upgrade the database whenever the app is loaded
initialize_database()

if __name__ == "__main__":
    app.run(debug=True)
