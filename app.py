from flask import Flask, request, jsonify, send_file, session
from flask_cors import CORS
import os, pickle, random, string, time
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
from dotenv import load_dotenv
from pymongo import MongoClient
from bson import ObjectId
from werkzeug.security import generate_password_hash, check_password_hash
import logging
import certifi
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ✅ Load .env
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "securebank-secret-2024")
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
# Set SESSION_COOKIE_SECURE=1 in the environment when serving over HTTPS.
# Defaults to off so the demo keeps working over plain HTTP on localhost.
app.config['SESSION_COOKIE_SECURE']   = os.getenv("SESSION_COOKIE_SECURE", "0") == "1"
app.config['SESSION_COOKIE_HTTPONLY'] = True
# CORS origins are configurable; comma-separate multiple origins in CORS_ORIGINS.
# Default "*" preserves existing behavior. Note: "*" + credentials is rejected by
# browsers, so set explicit origins (e.g. http://localhost:8000) for real cross-origin use.
_cors_origins = os.getenv("CORS_ORIGINS", "*")
_cors_origins = "*" if _cors_origins.strip() == "*" else [o.strip() for o in _cors_origins.split(",") if o.strip()]
CORS(app, supports_credentials=True, origins=_cors_origins)

# ── MongoDB ─────────────────────────────────────────────
MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "KeystrokeAuth")

if not MONGODB_URI:
    raise Exception("❌ MONGODB_URI not found. Check your .env file")

client = MongoClient(
    MONGODB_URI,
    tls=True,
    tlsCAFile=certifi.where(),
    serverSelectionTimeoutMS=30000
)

# Test connection
client.admin.command('ping')
logger.info("✅ MongoDB connected successfully")

# DB Collections
db             = client[DATABASE_NAME]
users_col      = db["users"]
profiles_col   = db["user_profiles"]
baseline_col   = db["user_baseline"]
txn_col        = db["transactions"]
loans_col      = db["loans"]
auth_logs_col  = db["auth_logs"]

# Admin credentials
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin@securebank")

# ── Per-User Model Directory ───────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), "user_models")
os.makedirs(MODELS_DIR, exist_ok=True)

def model_path(username):
    safe = "".join(c for c in username if c.isalnum() or c in ("-", "_"))
    return os.path.join(MODELS_DIR, f"{safe}.pkl")

def train_user_model(username):
    profile = profiles_col.find_one({"userId": username})
    if not profile or not profile.get("featureSamples"):
        return False

    samples = profile["featureSamples"]
    if len(samples) < 20:
        return False

    all_keys = sorted(set.intersection(*[set(s.keys()) for s in samples]))
    X = np.array([[s[k] for k in all_keys] for s in samples], dtype=float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # TUNED: nu increased to 0.15 to prevent overfitting to the enrollment samples
    clf = OneClassSVM(kernel="rbf", nu=0.15, gamma="scale")
    clf.fit(X_scaled)

    # Compute adaptive threshold from training data scores.
    # threshold = mean_score - 2.5 * std_score ensures the boundary
    # accommodates natural within-person typing variation, not just
    # the tight OC-SVM boundary which uses a fixed -0.4.
    train_scores = clf.decision_function(X_scaled)
    threshold = float(np.mean(train_scores) - 2.5 * np.std(train_scores))

    with open(model_path(username), "wb") as f:
        pickle.dump({
            "clf": clf, "scaler": scaler, "feature_keys": all_keys,
            "threshold": threshold
        }, f)

    logger.info(f"[train] {username}: scores mean={np.mean(train_scores):.3f} "
                f"std={np.std(train_scores):.3f} threshold={threshold:.3f}")
    return True

def load_user_model(username):
    path = model_path(username)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

# ── Helpers ──────────────────────────────────────────────────
def gen_account_number():
    while True:
        acc = ''.join(random.choices(string.digits, k=12))
        if not users_col.find_one({"account_number": acc}):
            return acc

def gen_txn_id():
    return 'TXN' + ''.join(random.choices(string.digits, k=10))

def require_login(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return jsonify({"error": "Not authenticated"}), 401
        return f(*args, **kwargs)
    return decorated

def get_current_user():
    if 'user_id' not in session:
        return None
    return users_col.find_one({"_id": ObjectId(session['user_id'])})

# ── Password hashing (with transparent migration of legacy plaintext) ──────
def verify_and_upgrade_password(user, password):
    """Return True if password matches. Transparently migrates any legacy
    plaintext password in the DB to a salted hash on first successful login,
    so existing accounts keep working without a manual migration step."""
    stored = user.get("password", "")
    # Werkzeug hashes are prefixed (e.g. "pbkdf2:..." / "scrypt:...").
    if stored.startswith(("pbkdf2:", "scrypt:", "argon2")):
        return check_password_hash(stored, password)
    # Legacy plaintext record: compare directly, then upgrade if it matches.
    if stored == password:
        users_col.update_one(
            {"_id": user["_id"]},
            {"$set": {"password": generate_password_hash(password)}}
        )
        return True
    return False

# ── Simple in-memory login throttle (dependency-free) ──────────────────────
# Generous limits so normal testing/demos never trip; only blunts brute force.
_LOGIN_ATTEMPTS = defaultdict(list)
LOGIN_MAX_ATTEMPTS = int(os.getenv("LOGIN_MAX_ATTEMPTS", 20))
LOGIN_WINDOW_SEC   = int(os.getenv("LOGIN_WINDOW_SEC", 300))

def login_throttled(key):
    now = time.time()
    recent = [t for t in _LOGIN_ATTEMPTS[key] if now - t < LOGIN_WINDOW_SEC]
    _LOGIN_ATTEMPTS[key] = recent
    return len(recent) >= LOGIN_MAX_ATTEMPTS

def record_login_attempt(key):
    _LOGIN_ATTEMPTS[key].append(time.time())

def clear_login_attempts(key):
    _LOGIN_ATTEMPTS.pop(key, None)

# ── Keystroke Feature Extraction ───────────────────────────────────────
def extract_features(keystrokes):
    if not keystrokes or len(keystrokes) < 5:
        return None
    dwell_times, flight_times = [], []
    
    for ks in keystrokes:
        dwell  = ks.get('dwellTime')
        flight = ks.get('flightTime')
        # FIXED: Sanitize data to ignore massive outliers caused by form navigation
        if dwell is not None and 0 < dwell < 1000: 
            dwell_times.append(float(dwell))
        if flight is not None and 0 < flight < 1500: 
            flight_times.append(float(flight))
            
    if len(dwell_times) < 3 or len(flight_times) < 3:
        return None
        
    da = np.array(dwell_times)
    fa = np.array(flight_times)
    
    return {
        'dwell_mean':    float(np.mean(da)),
        'dwell_std':     float(np.std(da)),
        'dwell_min':     float(np.min(da)),
        'dwell_max':     float(np.max(da)),
        'dwell_median':  float(np.median(da)),
        'dwell_q1':      float(np.percentile(da, 25)),
        'dwell_q3':      float(np.percentile(da, 75)),
        'flight_mean':   float(np.mean(fa)),
        'flight_std':    float(np.std(fa)),
        'flight_min':    float(np.min(fa)),
        'flight_max':    float(np.max(fa)),
        'flight_median': float(np.median(fa)),
        'flight_q1':     float(np.percentile(fa, 25)),
        'flight_q3':     float(np.percentile(fa, 75)),
        'dwell_cv':      float(np.std(da) / np.mean(da)) if np.mean(da) > 0 else 0,
        'flight_cv':     float(np.std(fa) / np.mean(fa)) if np.mean(fa) > 0 else 0,
        'typing_speed':  float(len(dwell_times) / max(sum(dwell_times) / 1000, 0.001)),
        'rhythm':        float(np.std(np.diff(da))) if len(da) > 2 else 0,
    }

def compute_stats(samples):
    if not samples: return {}
    stats, all_keys = {}, set()
    for s in samples: all_keys.update(s.keys())
    for key in all_keys:
        vals = [s[key] for s in samples if key in s and s[key] is not None]
        if len(vals) >= 2:
            arr = np.array(vals, dtype=float)
            stats[key] = {'mean': float(np.mean(arr)), 'std': float(np.std(arr))}
    return stats

def get_feature_analysis(username, features):
    """Return per-feature z-score breakdown for display on anomaly/success."""
    if not features: return []
    profile = profiles_col.find_one({"userId": username})
    if not profile or not profile.get("featureSamples"): return []
    stats = compute_stats(profile["featureSamples"])
    labels = {
        'dwell_mean': 'Key Hold Time (ms)',
        'flight_mean': 'Key Gap Time (ms)',
        'typing_speed': 'Typing Speed',
        'dwell_std': 'Hold Consistency',
        'flight_std': 'Gap Consistency',
        'rhythm': 'Rhythm Score',
    }
    result = []
    for feat, label in labels.items():
        if feat not in stats or feat not in features: continue
        std = stats[feat]['std']
        if std < 2.0: continue
        z = abs(features[feat] - stats[feat]['mean']) / std
        result.append({
            'name': label, 'current': round(features[feat], 1),
            'baseline': round(stats[feat]['mean'], 1),
            'z_score': round(z, 2), 'flagged': z > 3.5
        })
    return result

def compute_enrollment_quality(username):
    profile = profiles_col.find_one({"userId": username})
    if not profile or not profile.get("featureSamples"):
        return 0, "Weak"
    samples = profile["featureSamples"]
    if len(samples) < 10:
        return 0, "Weak"
    key_features = ['dwell_mean', 'flight_mean', 'typing_speed', 'dwell_std', 'flight_std']
    cvs = []
    for feat in key_features:
        vals = [s[feat] for s in samples if feat in s and s[feat] is not None]
        if len(vals) < 5: continue
        arr = np.array(vals, dtype=float)
        mean_val = float(np.mean(arr))
        if mean_val > 0:
            cvs.append(min(float(np.std(arr)) / mean_val, 1.0))
    if not cvs: return 0, "Weak"
    avg_cv = float(np.mean(cvs))
    score = max(0, min(100, int((1 - avg_cv / 0.5) * 100)))
    label = "Strong" if score >= 70 else "Moderate" if score >= 40 else "Weak"
    return score, label

def log_event(event_type, username, score=None, page=None, extra=None):
    try:
        auth_logs_col.insert_one({
            "event_type": event_type, "username": username,
            "timestamp": datetime.now(), "score": score,
            "page": page or "unknown", **(extra or {})
        })
    except Exception as e:
        logger.error(f"[log_event] {e}")

def verify_biometrics(username, keystrokes):
    """OC-SVM based verification — used only at login."""
    if not keystrokes or len(keystrokes) < 5:
        return False, 'insufficient_data', 0.0

    features = extract_features(keystrokes)
    if not features:
        return False, 'feature_error', 0.0

    bundle = load_user_model(username)
    if bundle:
        clf          = bundle["clf"]
        scaler       = bundle["scaler"]
        feature_keys = bundle["feature_keys"]
        try:
            x_vec    = np.array([[features.get(k, 0.0) for k in feature_keys]], dtype=float)
            x_scaled = scaler.transform(x_vec)
            raw_score  = float(clf.decision_function(x_scaled)[0])
            norm_score = float(1 / (1 + np.exp(-raw_score)))
            # Use the per-user adaptive threshold computed at enrollment.
            # Fall back to -0.4 only for models trained before this change.
            login_threshold = bundle.get("threshold", -0.4)
            is_anomaly = raw_score < login_threshold
            logger.info(f"[OC-SVM] {username}: score={raw_score:.3f} threshold={login_threshold:.3f} anomaly={is_anomaly}")
            return is_anomaly, ('anomaly' if is_anomaly else 'normal'), round(norm_score, 3)
        except Exception as e:
            logger.error(f"[OC-SVM] Inference error for {username}: {e}. Falling back to Z-score.")

    return verify_z_score(username, features=features)


def detect_bot(keystrokes):
    """Return (is_bot, cv) — flags suspiciously uniform timing typical of automation."""
    dwells  = [k.get('dwellTime')  for k in keystrokes if k.get('dwellTime')  and 0 < k['dwellTime']  < 1000]
    flights = [k.get('flightTime') for k in keystrokes if k.get('flightTime') and 0 < k['flightTime'] < 1500]
    if len(dwells) < 5 or len(flights) < 5:
        return False, None
    da, fa  = np.array(dwells, dtype=float), np.array(flights, dtype=float)
    dwell_cv  = float(np.std(da) / np.mean(da)) if np.mean(da) > 0 else 1.0
    flight_cv = float(np.std(fa) / np.mean(fa)) if np.mean(fa) > 0 else 1.0
    avg_cv = (dwell_cv + flight_cv) / 2
    # Human typing typically CV > 0.10; below 0.06 is robot-like
    return avg_cv < 0.06, round(avg_cv, 4)


def verify_z_score(username, keystrokes=None, features=None, z_threshold=3.5, anomaly_threshold=0.40):
    """Pure Z-score verification — used for in-session/transaction checks.
    Accepts pre-extracted features dict or raw keystrokes."""
    if features is None:
        if not keystrokes or len(keystrokes) < 5:
            return False, 'insufficient_data', 0.0
        features = extract_features(keystrokes)
        if not features:
            return False, 'feature_error', 0.0

    profile = profiles_col.find_one({"userId": username})
    if not profile or not profile.get("featureSamples"):
        return False, 'no_profile', 0.0
    samples = profile["featureSamples"]
    if len(samples) < 3:
        return False, 'insufficient_enrollment', 0.0
    stats = compute_stats(samples)
    if not stats:
        return False, 'no_stats', 0.0

    flagged, checked = 0, 0
    for feat_name, feat_val in features.items():
        if feat_name not in stats: continue
        std = stats[feat_name]['std']
        if std < 2.0: continue
        z = abs(feat_val - stats[feat_name]['mean']) / std
        if z > z_threshold: flagged += 1
        checked += 1
    if checked == 0:
        return False, 'no_valid_features', 0.0

    score      = flagged / checked
    is_anomaly = score > anomaly_threshold
    return is_anomaly, ('anomaly' if is_anomaly else 'normal'), round(score, 3)

# ── Page Routes ────────────────────────────────────────────────────────
@app.route("/")
def root(): return send_file("login.html")
@app.route("/login")
@app.route("/login.html")
def login_page(): return send_file("login.html")
@app.route("/register")
@app.route("/register.html")
def register_page(): return send_file("register.html")
@app.route("/enrollment")
@app.route("/enrollment.html")
def enrollment_page(): return send_file("enrollment.html")
@app.route("/dashboard")
@app.route("/dashboard.html")
def dashboard_page(): return send_file("dashboard.html")
@app.route("/transfer")
@app.route("/transfer.html")
def transfer_page(): return send_file("transfer.html")
@app.route("/loans")
@app.route("/loans.html")
def loans_page(): return send_file("loans.html")
@app.route("/logout")
@app.route("/logout.html")
def logout_page(): return send_file("logout.html")
@app.route("/biometrics")
@app.route("/biometrics.html")
def biometrics_page(): return send_file("biometrics.html")

# ── API ────────────────────────────────────────────────────────────────
@app.route("/api/health")
def health():
    client.admin.command('ping')
    return jsonify({"status": "healthy", "ts": datetime.now().isoformat()})

@app.route("/api/register", methods=["POST"])
def api_register():
    d = request.get_json() or {}
    username = (d.get("username") or "").strip()
    password = (d.get("password") or "").strip()
    name     = (d.get("full_name") or "").strip()
    email    = (d.get("email") or "").strip()
    phone    = (d.get("phone") or "").strip()
    if not all([username, password, name, email]):
        return jsonify({"error": "All fields required"}), 400
    if users_col.find_one({"username": username}):
        return jsonify({"error": "Username already taken"}), 400
    acc  = gen_account_number()
    ifsc = "SCBK0" + ''.join(random.choices(string.digits, k=6))
    users_col.insert_one({
        "username": username, "password": generate_password_hash(password),
        "full_name": name, "email": email, "phone": phone,
        "account_number": acc, "ifsc": ifsc,
        "account_type": "Savings", "balance": 1000.0,
        "enrolled": False, "created_at": datetime.now(), "status": "active",
    })
    return jsonify({"success": True, "account_number": acc, "ifsc": ifsc, "welcome_bonus": 1000.0})

@app.route("/api/login", methods=["POST"])
def api_login():
    d          = request.get_json() or {}
    username   = (d.get("username") or "").strip()
    password   = (d.get("password") or "").strip()
    keystrokes = d.get("keystrokes") or []

    throttle_key = f"{request.remote_addr}:{username}"
    if login_throttled(throttle_key):
        log_event("login_blocked", username or "unknown", page="login")
        return jsonify({"error": "Too many attempts. Please wait a few minutes and try again."}), 429

    user = users_col.find_one({"username": username})
    if not user or not verify_and_upgrade_password(user, password):
        record_login_attempt(throttle_key)
        log_event("login_failed", username or "unknown", page="login")
        return jsonify({"error": "Invalid credentials"}), 401

    ks_status = "skipped"
    bio_score = None
    feature_analysis = []
    bot_detected, bot_cv = detect_bot(keystrokes) if keystrokes else (False, None)
    if user.get("enrolled"):
        # Fail closed: an enrolled user MUST present valid keystroke biometrics.
        # The frontend always sends >=20 keystrokes for enrolled users, so this
        # only blocks the bypass where keystrokes are omitted entirely.
        if not keystrokes or len(keystrokes) < 5:
            record_login_attempt(throttle_key)
            log_event("login_blocked", username, page="login")
            return jsonify({
                "error": "Biometric verification required. Login blocked.",
                "keystrokeStatus": "missing_biometrics"
            }), 403
        is_anomaly, ks_status, bio_score = verify_biometrics(username, keystrokes)
        raw_features = extract_features(keystrokes)
        feature_analysis = get_feature_analysis(username, raw_features)
        if raw_features:
            session['last_bio_features'] = raw_features
        if is_anomaly:
            record_login_attempt(throttle_key)
            log_event("login_blocked", username, score=bio_score, page="login",
                      extra={"bot_detected": bot_detected})
            return jsonify({
                "error": "Biometric mismatch. Login blocked.",
                "keystrokeStatus": "anomaly", "score": bio_score,
                "feature_analysis": feature_analysis,
                "bot_detected": bot_detected, "bot_cv": bot_cv
            }), 403
    clear_login_attempts(throttle_key)
    session['user_id']  = str(user['_id'])
    session['username'] = username
    log_event("login_success", username, score=bio_score, page="login")
    # Adaptive learning: on every successful biometric login, push keystroke features
    # into the profile and retrain the model every 5 new samples so it stays current.
    if user.get("enrolled") and ks_status == "normal":
        adaptive_features = session.get("last_bio_features")
        if adaptive_features:
            profiles_col.update_one(
                {"userId": username},
                {"$push": {"featureSamples": adaptive_features},
                 "$set":  {"updatedAt": datetime.now()}}
            )
            pdoc = profiles_col.find_one({"userId": username}, {"featureSamples": 1})
            if pdoc:
                total = len(pdoc.get("featureSamples", []))
                if total % 5 == 0:
                    train_user_model(username)
                    logger.info(f"[adaptive] {username}: retrained at {total} samples")
    return jsonify({
        "success": True, "username": username, "full_name": user.get("full_name"),
        "account_number": user.get("account_number"),
        "enrolled": user.get("enrolled", False), "keystrokeStatus": ks_status,
        "bio_score": bio_score, "feature_analysis": feature_analysis,
        "bot_detected": bot_detected, "bot_cv": bot_cv
    })

@app.route("/api/logout", methods=["POST"])
def api_logout():
    session.clear()
    return jsonify({"success": True})

@app.route("/api/save_baseline", methods=["POST"])
def api_save_baseline():
    d          = request.get_json() or {}
    typed_text = d.get("typedText", "")
    keystrokes = d.get("keystrokes", [])
    user_id    = (d.get("userId") or "").strip()
    if not typed_text or len(typed_text.strip()) < 50:
        return jsonify({"error": "Type at least 50 characters"}), 400
    if not keystrokes or len(keystrokes) < 10:
        return jsonify({"error": "Not enough keystroke data"}), 400
    baseline_col.insert_one({"typedText": typed_text, "keystrokes": keystrokes,
                              "sampleNumber": d.get("sampleNumber", 0),
                              "createdAt": datetime.now(), "userId": user_id})
    features = extract_features(keystrokes)
    if features:
        profiles_col.update_one(
            {"userId": user_id},
            {"$setOnInsert": {"userId": user_id, "createdAt": datetime.now()},
             "$push": {"featureSamples": features},
             "$set":  {"updatedAt": datetime.now()}},
            upsert=True,
        )
    total = baseline_col.count_documents({"userId": user_id})
    quality_score, quality_label = 0, ""
    if total >= 30:
        users_col.update_one({"username": user_id}, {"$set": {"enrolled": True}})
        train_user_model(user_id)
        quality_score, quality_label = compute_enrollment_quality(user_id)
    return jsonify({"success": True, "totalSamples": total, "enrollmentComplete": total >= 30,
                    "qualityScore": quality_score, "qualityLabel": quality_label})

@app.route("/api/verify", methods=["POST"])
def api_verify():
    d          = request.get_json() or {}
    keystrokes = d.get("keystrokes", [])
    user_id    = (d.get("userId") or "").strip()
    if not keystrokes or len(keystrokes) < 5:
        return jsonify({"status": "insufficient_data"}), 200
    is_anomaly, status, score = verify_biometrics(user_id, keystrokes)
    return jsonify({"status": status, "score": score})

@app.route("/api/verify_continuous", methods=["POST"])
def api_verify_continuous():
    """Background continuous auth — Z-score only, relaxed thresholds for free-form typing."""
    d          = request.get_json() or {}
    keystrokes = d.get("keystrokes", [])
    user_id    = (d.get("userId") or "").strip()

    if not keystrokes or len(keystrokes) < 10:
        return jsonify({"status": "insufficient_data"}), 200

    is_anomaly, status, score = verify_z_score(
        user_id, keystrokes=keystrokes,
        z_threshold=4.5,       # needs to be 4.5 std devs off — tolerates natural variation
        anomaly_threshold=0.50 # 50% of features must flag before triggering
    )
    return jsonify({"status": status, "score": score})

@app.route("/api/account")
@require_login
def api_account():
    user = get_current_user()
    if not user: return jsonify({"error": "Not found"}), 404
    active_loans = list(loans_col.find(
        {"username": session['username'], "status": {"$in": ["approved","active"]}}, {"_id": 0}))
    loan_outstanding = sum(l.get("outstanding", 0) for l in active_loans)
    return jsonify({
        "full_name": user.get("full_name"), "username": user.get("username"),
        "account_number": user.get("account_number"), "ifsc": user.get("ifsc"),
        "account_type": user.get("account_type", "Savings"), "balance": user.get("balance", 0),
        "email": user.get("email"), "phone": user.get("phone"),
        "enrolled": user.get("enrolled", False),
        "created_at": user.get("created_at").isoformat() if user.get("created_at") else None,
        "loan_outstanding": loan_outstanding,
    })

@app.route("/api/transfer", methods=["POST"])
@require_login
def api_transfer():
    d          = request.get_json() or {}
    to_account = (d.get("to_account") or "").strip()
    try:
        amount = float(d.get("amount") or 0)
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid amount"}), 400
    note       = (d.get("note") or "").strip()
    keystrokes = d.get("keystrokes") or []
    if amount <= 0:    return jsonify({"error": "Invalid amount"}), 400
    if not to_account: return jsonify({"error": "Recipient required"}), 400
    sender = get_current_user()
    if not sender: return jsonify({"error": "Session expired"}), 401
    if sender.get("enrolled"):
        # Fail closed: enrolled users must present biometrics for a transfer.
        if not keystrokes or len(keystrokes) < 5:
            log_event("transfer_blocked", session['username'], page="transfer",
                      extra={"amount": amount, "to_account": to_account})
            return jsonify({"error": "Biometric verification required — transfer blocked",
                            "keystrokeStatus": "missing_biometrics"}), 403
        is_anomaly, status, score = verify_z_score(session['username'], keystrokes=keystrokes)
        if is_anomaly:
            log_event("transfer_blocked", session['username'], score=score, page="transfer",
                      extra={"amount": amount, "to_account": to_account})
            return jsonify({"error": "Biometric verification failed — transfer blocked",
                            "keystrokeStatus": "anomaly", "score": score}), 403
    if sender.get("account_number") == to_account:
        return jsonify({"error": "Cannot transfer to your own account"}), 400
    recipient = users_col.find_one({"account_number": to_account})
    if not recipient: return jsonify({"error": f"Account {to_account} not found"}), 404
    now    = datetime.now()
    txn_id = gen_txn_id()
    # Atomic debit: only deduct if the balance still covers the amount. This
    # folds the balance check and the deduction into one indivisible operation,
    # so two concurrent transfers can't both pass a stale check and overdraw.
    debit = users_col.update_one(
        {"_id": sender["_id"], "balance": {"$gte": amount}},
        {"$inc": {"balance": -amount}}
    )
    if debit.modified_count == 0:
        return jsonify({"error": "Insufficient balance"}), 400
    users_col.update_one({"_id": recipient["_id"]}, {"$inc": {"balance":  amount}})
    # Read post-update balances so the recorded balance_after is accurate.
    sender_after    = users_col.find_one({"_id": sender["_id"]})
    recipient_after = users_col.find_one({"_id": recipient["_id"]})
    txn_col.insert_many([
        {"txn_id": txn_id, "type": "debit",  "amount": amount,
         "from_account": sender["account_number"], "to_account": to_account,
         "from_name": sender["full_name"], "to_name": recipient["full_name"],
         "note": note, "timestamp": now, "username": session['username'],
         "balance_after": sender_after["balance"]},
        {"txn_id": txn_id, "type": "credit", "amount": amount,
         "from_account": sender["account_number"], "to_account": to_account,
         "from_name": sender["full_name"], "to_name": recipient["full_name"],
         "note": note, "timestamp": now, "username": recipient["username"],
         "balance_after": recipient_after["balance"]},
    ])
    return jsonify({"success": True, "txn_id": txn_id, "amount": amount,
                    "to_name": recipient["full_name"], "to_account": to_account,
                    "new_balance": sender_after["balance"], "timestamp": now.isoformat()})

@app.route("/api/transactions")
@require_login
def api_transactions():
    page     = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 20))
    txns     = list(txn_col.find({"username": session['username']}, {"_id": 0})
                    .sort("timestamp", -1).skip((page-1)*per_page).limit(per_page))
    total    = txn_col.count_documents({"username": session['username']})
    for t in txns:
        if isinstance(t.get("timestamp"), datetime): t["timestamp"] = t["timestamp"].isoformat()
    return jsonify({"transactions": txns, "total": total})

@app.route("/api/lookup_account")
@require_login
def api_lookup():
    acc = (request.args.get("account_number") or "").strip()
    if not acc: return jsonify({"error": "Required"}), 400
    user = users_col.find_one({"account_number": acc}, {"full_name":1,"account_number":1,"account_type":1})
    if not user: return jsonify({"error": "Account not found"}), 404
    return jsonify({"full_name": user["full_name"], "account_number": acc,
                    "account_type": user.get("account_type","Savings")})

@app.route("/api/loan/apply", methods=["POST"])
@require_login
def api_apply_loan():
    d             = request.get_json() or {}
    loan_type     = (d.get("loan_type") or "").strip()
    try:
        amount        = float(d.get("amount") or 0)
        tenure_months = int(d.get("tenure_months") or 0)
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid amount or tenure"}), 400
    purpose       = (d.get("purpose") or "").strip()
    TYPES = {
        "personal":  {"rate": 12.0, "max": 500000,  "label": "Personal Loan"},
        "home":      {"rate":  8.5, "max": 5000000, "label": "Home Loan"},
        "education": {"rate":  9.0, "max": 1000000, "label": "Education Loan"},
        "vehicle":   {"rate": 10.5, "max": 1500000, "label": "Vehicle Loan"},
        "business":  {"rate": 11.0, "max": 2000000, "label": "Business Loan"},
    }
    if loan_type not in TYPES: return jsonify({"error": "Invalid loan type"}), 400
    if amount <= 0 or amount > TYPES[loan_type]["max"]:
        return jsonify({"error": f"Amount must be between ₹1 and ₹{TYPES[loan_type]['max']:,}"}), 400
    if tenure_months < 6 or tenure_months > 360:
        return jsonify({"error": "Tenure must be 6–360 months"}), 400
    rate = TYPES[loan_type]["rate"]
    r    = rate / 12 / 100
    emi  = round(amount * r * (1+r)**tenure_months / ((1+r)**tenure_months - 1), 2)
    total    = round(emi * tenure_months, 2)
    interest = round(total - amount, 2)
    user     = get_current_user()
    status   = "approved" if user.get("balance", 0) >= amount * 0.2 else "pending"
    loan_id  = "LN" + ''.join(random.choices(string.digits, k=8))
    loans_col.insert_one({
        "loan_id": loan_id, "username": session['username'],
        "loan_type": loan_type, "loan_label": TYPES[loan_type]["label"],
        "amount": amount, "outstanding": amount,
        "tenure_months": tenure_months, "interest_rate": rate,
        "emi": emi, "total_payable": total, "total_interest": interest,
        "purpose": purpose, "status": status, "applied_at": datetime.now(),
        "disbursed_at": datetime.now() if status == "approved" else None,
        "next_emi_date": (datetime.now()+timedelta(days=30)).date().isoformat() if status=="approved" else None,
    })
    if status == "approved":
        users_col.update_one({"username": session['username']}, {"$inc": {"balance": amount}})
        txn_col.insert_one({
            "txn_id": gen_txn_id(), "type": "credit", "amount": amount,
            "from_account": "BANK", "to_account": user["account_number"],
            "from_name": "SecureBank Loans", "to_name": user["full_name"],
            "note": f"{TYPES[loan_type]['label']} disbursement",
            "timestamp": datetime.now(), "username": session['username'],
        })
    return jsonify({"success": True, "loan_id": loan_id, "status": status,
                    "emi": emi, "total_payable": total, "total_interest": interest,
                    "interest_rate": rate, "disbursed": status == "approved"})

@app.route("/api/loans")
@require_login
def api_loans():
    loans = list(loans_col.find({"username": session['username']}, {"_id": 0}).sort("applied_at", -1))
    for l in loans:
        if isinstance(l.get("applied_at"),   datetime): l["applied_at"]   = l["applied_at"].isoformat()
        if isinstance(l.get("disbursed_at"), datetime): l["disbursed_at"] = l["disbursed_at"].isoformat()
    return jsonify({"loans": loans})

@app.route("/api/loan/pay_emi", methods=["POST"])
@require_login
def api_pay_emi():
    d       = request.get_json() or {}
    loan_id = (d.get("loan_id") or "").strip()
    loan    = loans_col.find_one({"loan_id": loan_id, "username": session['username']})
    if not loan: return jsonify({"error": "Loan not found"}), 404
    if loan["status"] not in ("approved","active"): return jsonify({"error": "Loan not active"}), 400
    user = get_current_user()
    emi  = loan["emi"]
    if user["balance"] < emi: return jsonify({"error": f"Insufficient balance. EMI is ₹{emi:,.2f}"}), 400
    new_out    = max(0, loan["outstanding"] - emi)
    new_status = "closed" if new_out <= 0 else "active"
    # Atomic debit: only deduct the EMI if the balance still covers it.
    paid = users_col.update_one(
        {"username": session['username'], "balance": {"$gte": emi}},
        {"$inc": {"balance": -emi}}
    )
    if paid.modified_count == 0:
        return jsonify({"error": f"Insufficient balance. EMI is ₹{emi:,.2f}"}), 400
    loans_col.update_one({"loan_id": loan_id}, {"$set": {
        "outstanding": new_out, "status": new_status,
        "next_emi_date": (datetime.now()+timedelta(days=30)).date().isoformat(),
    }})
    txn_col.insert_one({
        "txn_id": gen_txn_id(), "type": "debit", "amount": emi,
        "from_account": user["account_number"], "to_account": "BANK",
        "from_name": user["full_name"], "to_name": "SecureBank Loans",
        "note": f"EMI payment — {loan['loan_label']} ({loan_id})",
        "timestamp": datetime.now(), "username": session['username'],
    })
    updated = users_col.find_one({"username": session['username']})
    return jsonify({"success": True, "emi_paid": emi, "outstanding": new_out,
                    "loan_status": new_status, "new_balance": updated["balance"]})

@app.route("/api/retrain", methods=["POST"])
@require_login
def api_retrain():
    username = session['username']
    success  = train_user_model(username)
    if success:
        return jsonify({"success": True, "message": f"Model retrained for {username}."})
    return jsonify({"success": False, "message": "Not enough samples to train."}), 400

@app.route("/api/profile_stats")
@require_login
def api_profile_stats():
    username = session['username']
    profile  = profiles_col.find_one({"userId": username})
    if not profile or not profile.get("featureSamples"):
        return jsonify({"enrolled": False})
    samples = profile["featureSamples"]
    stats   = compute_stats(samples)
    quality_score, quality_label = compute_enrollment_quality(username)
    return jsonify({
        "enrolled":        True,
        "sample_count":    len(samples),
        "avg_dwell_ms":    round(stats.get("dwell_mean", {}).get("mean", 0)),
        "avg_flight_ms":   round(stats.get("flight_mean", {}).get("mean", 0)),
        "typing_speed":    round(stats.get("typing_speed", {}).get("mean", 0), 1),
        "quality_score":   quality_score,
        "quality_label":   quality_label
    })

@app.route("/api/baseline_hints")
def api_baseline_hints():
    """Return aggregate stats for live risk meter on login page (no raw data)."""
    username = (request.args.get("username") or "").strip()
    if not username: return jsonify({"available": False})
    profile = profiles_col.find_one({"userId": username})
    if not profile or not profile.get("featureSamples") or len(profile["featureSamples"]) < 10:
        return jsonify({"available": False})
    stats  = compute_stats(profile["featureSamples"])
    result = {}
    for feat in ['dwell_mean', 'flight_mean', 'typing_speed']:
        if feat in stats:
            result[feat] = {"mean": round(stats[feat]["mean"], 2), "std": round(stats[feat]["std"], 2)}
    return jsonify({"available": True, "stats": result})

@app.route("/api/login_activity")
@require_login
def api_login_activity():
    username = session['username']
    logs = list(auth_logs_col.find(
        {"username": username, "event_type": {"$in": ["login_success", "login_failed", "login_blocked"]}},
        {"timestamp": 1, "event_type": 1, "_id": 0}
    ).sort("timestamp", -1).limit(200))
    hour_counts = [0] * 24
    for l in logs:
        if isinstance(l.get("timestamp"), datetime):
            hour_counts[l["timestamp"].hour] += 1
    return jsonify({"hour_distribution": hour_counts, "total": len(logs)})


@app.route("/api/ocsvm_boundary")
@require_login
def api_ocsvm_boundary():
    username = session['username']
    bundle   = load_user_model(username)
    if not bundle:
        return jsonify({"available": False, "reason": "no_model"})
    profile = profiles_col.find_one({"userId": username})
    if not profile or not profile.get("featureSamples") or len(profile["featureSamples"]) < 10:
        return jsonify({"available": False, "reason": "insufficient_samples"})

    clf, scaler, feature_keys = bundle["clf"], bundle["scaler"], bundle["feature_keys"]

    X = np.array([[s.get(k, 0.0) for k in feature_keys]
                  for s in profile["featureSamples"]], dtype=float)
    X_scaled = scaler.transform(X)

    # PCA → 2D, then standardise so axes are equal scale
    pca       = PCA(n_components=2, random_state=42)
    X_2d      = pca.fit_transform(X_scaled)
    scaler_2d = StandardScaler()
    X_2d_norm = scaler_2d.fit_transform(X_2d)

    # ── Mahalanobis ellipse (always clean, always one closed curve) ───────
    # The OC-SVM is still used for actual auth (18D). This 2D visualisation
    # uses a Mahalanobis distance ellipse so the displayed boundary is always
    # a perfect smooth ellipse — no irregular blobs, no isolated islands.
    mean_2d = X_2d_norm.mean(axis=0)
    cov_2d  = np.cov(X_2d_norm.T) + np.eye(2) * 1e-6   # regularise
    cov_inv = np.linalg.inv(cov_2d)

    # chi2(0.95, df=2) = 5.991  →  Mahalanobis radius ≈ 2.45
    MAHAL_THRESH = 2.45

    # Score = MAHAL_THRESH - distance  (positive inside ellipse, negative outside)
    half  = MAHAL_THRESH + 2.0
    x_mid, y_mid = float(mean_2d[0]), float(mean_2d[1])
    x_min, x_max = x_mid - half, x_mid + half
    y_min, y_max = y_mid - half, y_mid + half

    GRID = 70
    grid_scores = np.zeros((GRID, GRID))
    for ri, yi in enumerate(np.linspace(y_min, y_max, GRID)):
        for ci, xi in enumerate(np.linspace(x_min, x_max, GRID)):
            diff = np.array([xi, yi]) - mean_2d
            dist = float(np.sqrt(max(0.0, float(diff @ cov_inv @ diff))))
            grid_scores[ri, ci] = MAHAL_THRESH - dist

    # Current login point
    current_point, current_score, orig_score = None, None, None
    last_feat = session.get("last_bio_features")
    if last_feat:
        x_cur        = np.array([[last_feat.get(k, 0.0) for k in feature_keys]], dtype=float)
        x_cur_scaled = scaler.transform(x_cur)
        x_cur_2d     = pca.transform(x_cur_scaled)
        x_cur_norm   = scaler_2d.transform(x_cur_2d)
        diff_cur = x_cur_norm[0] - mean_2d
        dist_cur = float(np.sqrt(max(0.0, float(diff_cur @ cov_inv @ diff_cur))))
        current_point = [round(float(x_cur_norm[0,0]),4), round(float(x_cur_norm[0,1]),4)]
        current_score = round(MAHAL_THRESH - dist_cur, 4)
        orig_score    = round(float(clf.decision_function(x_cur_scaled)[0]), 4)

    return jsonify({
        "available":       True,
        "training_points": [[round(float(p[0]),4), round(float(p[1]),4)] for p in X_2d_norm],
        "grid_scores":     [[round(float(v),4) for v in row] for row in grid_scores.tolist()],
        "x_range":         [round(float(x_min),4), round(float(x_max),4)],
        "y_range":         [round(float(y_min),4), round(float(y_max),4)],
        "threshold":       0.0,
        "current_point":   current_point,
        "current_score":   current_score,
        "orig_score":      orig_score,
    })

@app.route("/api/log_event", methods=["POST"])
@require_login
def api_log_event():
    d = request.get_json() or {}
    log_event(
        d.get("event_type", "unknown"),
        session.get("username", "unknown"),
        score=d.get("score"),
        page=d.get("page"),
    )
    return jsonify({"success": True})

# ── Admin ──────────────────────────────────────────────────────────────

def require_admin(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("admin"):
            return jsonify({"error": "Admin access required"}), 403
        return f(*args, **kwargs)
    return decorated

@app.route("/admin")
@app.route("/admin.html")
def admin_page(): return send_file("admin.html")

@app.route("/api/admin/login", methods=["POST"])
def api_admin_login():
    d = request.get_json() or {}
    if d.get("username") == ADMIN_USERNAME and d.get("password") == ADMIN_PASSWORD:
        session["admin"] = True
        return jsonify({"success": True})
    return jsonify({"error": "Invalid admin credentials"}), 401

@app.route("/api/admin/logout", methods=["POST"])
def api_admin_logout():
    session.pop("admin", None)
    return jsonify({"success": True})

@app.route("/api/admin/stats")
@require_admin
def api_admin_stats():
    total_users    = users_col.count_documents({})
    enrolled_users = users_col.count_documents({"enrolled": True})
    total_events   = auth_logs_col.count_documents({})
    today_start    = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    blocked_today  = auth_logs_col.count_documents({
        "event_type": {"$in": ["login_blocked", "transfer_blocked", "session_terminated"]},
        "timestamp": {"$gte": today_start}
    })
    return jsonify({
        "total_users": total_users, "enrolled_users": enrolled_users,
        "total_events": total_events, "blocked_today": blocked_today
    })

@app.route("/api/admin/users")
@require_admin
def api_admin_users():
    users = list(users_col.find({}, {
        "username":1, "full_name":1, "email":1, "enrolled":1,
        "account_number":1, "balance":1, "created_at":1, "status":1
    }).sort("created_at", -1))
    for u in users:
        u["_id"] = str(u["_id"])
        if isinstance(u.get("created_at"), datetime):
            u["created_at"] = u["created_at"].isoformat()
    return jsonify({"users": users})

@app.route("/api/admin/logs")
@require_admin
def api_admin_logs():
    page     = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 50))
    logs = list(auth_logs_col.find({}, {"_id": 0})
                .sort("timestamp", -1).skip((page-1)*per_page).limit(per_page))
    total = auth_logs_col.count_documents({})
    for l in logs:
        if isinstance(l.get("timestamp"), datetime):
            l["timestamp"] = l["timestamp"].isoformat()
    return jsonify({"logs": logs, "total": total})

@app.route("/api/admin/user_events")
@require_admin
def api_admin_user_events():
    username = (request.args.get("username") or "").strip()
    if not username: return jsonify({"error": "username required"}), 400
    events = list(auth_logs_col.find({"username": username}, {"_id": 0})
                  .sort("timestamp", -1).limit(50))
    for e in events:
        if isinstance(e.get("timestamp"), datetime):
            e["timestamp"] = e["timestamp"].isoformat()
    return jsonify({"events": events, "username": username})

@app.route("/api/admin/simulate_attack", methods=["POST"])
@require_admin
def api_admin_simulate_attack():
    d          = request.get_json() or {}
    username   = (d.get("username") or "").strip()
    keystrokes = d.get("keystrokes") or []
    if not username:
        return jsonify({"error": "username required"}), 400
    user = users_col.find_one({"username": username})
    if not user or not user.get("enrolled"):
        return jsonify({"error": "User not found or not enrolled"}), 404
    if len(keystrokes) < 5:
        return jsonify({"error": "Not enough keystroke data (need 5+)"}), 400
    features = extract_features(keystrokes)
    if not features:
        return jsonify({"error": "Could not extract features"}), 400
    bundle = load_user_model(username)
    if not bundle:
        return jsonify({"error": "No trained model found for this user"}), 404
    clf          = bundle["clf"]
    scaler       = bundle["scaler"]
    feature_keys = bundle["feature_keys"]
    threshold    = bundle.get("threshold", -0.4)
    x_vec    = np.array([[features.get(k, 0.0) for k in feature_keys]], dtype=float)
    x_scaled = scaler.transform(x_vec)
    raw_score  = float(clf.decision_function(x_scaled)[0])
    norm_score = float(1 / (1 + np.exp(-raw_score)))
    blocked    = raw_score < threshold
    bot_detected, bot_cv = detect_bot(keystrokes)
    feature_analysis = get_feature_analysis(username, features)
    return jsonify({
        "blocked":          blocked,
        "raw_score":        round(raw_score, 4),
        "norm_score":       round(norm_score, 4),
        "threshold":        round(threshold, 4),
        "bot_detected":     bot_detected,
        "bot_cv":           bot_cv,
        "feature_analysis": feature_analysis,
    })

# ── New Analytics Endpoints ────────────────────────────────────────────────

@app.route("/api/risk_timeline")
@require_login
def api_risk_timeline():
    """Return per-login biometric scores over time for the risk timeline chart."""
    username = session['username']
    logs = list(auth_logs_col.find(
        {"username": username,
         "event_type": {"$in": ["login_success", "login_blocked"]},
         "score": {"$ne": None}},
        {"timestamp": 1, "event_type": 1, "score": 1, "_id": 0}
    ).sort("timestamp", -1).limit(40))
    logs.reverse()
    result = [{
        "ts":      l["timestamp"].isoformat() if isinstance(l.get("timestamp"), datetime) else None,
        "score":   round(float(l["score"]), 4) if l.get("score") is not None else None,
        "blocked": l["event_type"] == "login_blocked"
    } for l in logs]
    return jsonify({"timeline": result})


@app.route("/api/key_heatmap")
@require_login
def api_key_heatmap():
    """Return per-key mean dwell time computed from enrollment raw keystroke logs."""
    username = session['username']
    docs = list(baseline_col.find({"userId": username}, {"keystrokes": 1, "_id": 0}))
    if not docs:
        return jsonify({"available": False})
    per_key = {}
    for doc in docs:
        for ks in doc.get("keystrokes", []):
            key = (ks.get("key") or "").lower()
            dwell = ks.get("dwellTime")
            if key and len(key) == 1 and dwell and 0 < dwell < 1000:
                per_key.setdefault(key, []).append(dwell)
    result = {k: round(float(np.mean(v)), 1) for k, v in per_key.items() if len(v) >= 3}
    if not result:
        return jsonify({"available": False})
    return jsonify({"available": True, "key_timing": result})


@app.route("/api/drift_analysis")
@require_login
def api_drift_analysis():
    """Compare early vs recent enrollment samples to detect gradual typing drift."""
    username = session['username']
    profile  = profiles_col.find_one({"userId": username})
    if not profile or not profile.get("featureSamples"):
        return jsonify({"available": False})
    samples = profile["featureSamples"]
    if len(samples) < 20:
        return jsonify({"available": False, "reason": "need_more_samples", "count": len(samples)})
    n     = len(samples)
    third = max(5, n // 3)
    early  = samples[:third]
    recent = samples[-third:]
    feat_labels = {
        'dwell_mean':  'Key Hold Time (ms)',
        'flight_mean': 'Key Gap Time (ms)',
        'typing_speed':'Typing Speed (keys/s)',
        'dwell_std':   'Hold Consistency',
        'flight_std':  'Gap Consistency',
    }
    drift = {}
    for feat, label in feat_labels.items():
        ev = [s[feat] for s in early  if feat in s and s[feat] is not None]
        rv = [s[feat] for s in recent if feat in s and s[feat] is not None]
        if ev and rv:
            em, rm = float(np.mean(ev)), float(np.mean(rv))
            drift[feat] = {
                "label":      label,
                "early":      round(em, 2),
                "recent":     round(rm, 2),
                "change_pct": round((rm - em) / max(abs(em), 0.001) * 100, 1)
            }
    return jsonify({"available": True, "drift": drift,
                    "sample_count": n, "window_size": third})


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    # debug defaults to ON so local dev is unchanged; set FLASK_DEBUG=0 in
    # any deployed/shared environment — the Werkzeug debugger allows RCE.
    debug = os.getenv("FLASK_DEBUG", "1") == "1"
    app.run(host=host, port=port, debug=debug)