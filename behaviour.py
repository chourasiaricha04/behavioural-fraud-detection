"""
Mouse, touch and continuous-session behaviour for the fraud detection system.

Two kinds of data are handled here:

1. POINTER PATTERN TASK (enrollment + login)
   The user clicks / taps 8 targets that appear one after another, then drags a
   "slide to confirm" handle. Because everybody does the same task, the
   measurements are directly comparable between enrollment and login.

2. SESSION WINDOWS (continuous monitoring)
   While the user is inside the bank (account, transfer pages) the browser sends
   a summary of the last ~10 seconds of mouse / touch / keyboard use. These
   windows are compared with the user's own "normal session" baseline, so a
   change of person in the middle of a session can be detected.

Both use the same Scaled Manhattan idea as the keystroke model:
    distance = average over features of |value - usual| / usual variation
"""

import math

import numpy as np

# ---------------------------------------------------------------- settings

POINTER_TARGETS = 8          # targets in one pattern task
POINTER_SAMPLES = 3          # pattern tasks needed to build a mouse / touch profile
POINTER_LIMIT = 1.2          # distance above this is unusual (set from simulation; re-tune with real users)
POINTER_MIN_SPREAD = 0.25    # allowed variation is at least 25% of the usual value

SESSION_LIMIT = 2.0          # upper bound of the personal session limit
BASELINE_ADD_BELOW = 0.8     # only clearly normal windows are added to the baseline
SESSION_MIN_SPREAD = 0.25
BASELINE_MIN_WINDOWS = 6     # windows needed before a session baseline is used
BASELINE_MAX_WINDOWS = 60    # keep only the newest windows (behaviour drifts)

# Weights from the project design: R = 0.40 K + 0.35 M + 0.25 T
WEIGHTS = {"keyboard": 0.40, "mouse": 0.35, "touch": 0.25}

POINTER_FEATURES = {
    "mouse": [
        "reaction_mean", "reaction_std", "press_mean", "press_std", "offset_mean",
        "move_speed_mean", "move_peak_mean", "straightness_mean",
        "drag_duration", "drag_speed", "drag_straightness", "drag_speed_cv",
    ],
    "touch": [
        "reaction_mean", "reaction_std", "press_mean", "press_std", "offset_mean",
        "drag_duration", "drag_speed", "drag_straightness", "drag_speed_cv",
    ],
}

FEATURE_LABELS = {
    "reaction_mean": "reaction time",
    "reaction_std": "reaction consistency",
    "press_mean": "click / tap duration",
    "press_std": "click / tap consistency",
    "offset_mean": "aiming accuracy",
    "move_speed_mean": "mouse speed",
    "move_peak_mean": "mouse peak speed",
    "straightness_mean": "movement path shape",
    "drag_duration": "slide duration",
    "drag_speed": "slide speed",
    "drag_straightness": "slide path shape",
    "drag_speed_cv": "slide smoothness",
    "speed_median": "mouse speed",
    "speed_p90": "fast mouse movements",
    "straightness_median": "movement path shape",
    "segment_duration_median": "movement length",
    "direction_changes": "direction changes",
    "click_press_mean": "click duration",
    "tap_press_mean": "tap duration",
    "swipe_speed_median": "swipe speed",
    "swipe_duration_median": "swipe duration",
    "swipe_straightness_median": "swipe path shape",
    "key_dwell_median": "key hold time",
    "key_flight_median": "time between keys",
}


def device_name(raw):
    """Pointer Events report 'mouse', 'touch' or 'pen'. A pen is treated as touch."""
    return "mouse" if raw == "mouse" else "touch"


# ---------------------------------------------------------------- small helpers

def _dist(x0, y0, x1, y1):
    return math.hypot(x1 - x0, y1 - y0)


def _path_length(points):
    return sum(_dist(points[i][1], points[i][2], points[i + 1][1], points[i + 1][2])
               for i in range(len(points) - 1))


def _clean_points(raw, limit=4000):
    """[[t, x, y], ...] -> list of float triples, sorted by time."""
    points = []
    for p in (raw or [])[:limit]:
        t, x, y = float(p[0]), float(p[1]), float(p[2])
        if not all(math.isfinite(v) for v in (t, x, y)):
            raise ValueError("bad point")
        points.append((t, x, y))
    points.sort(key=lambda p: p[0])
    return points


def _speeds(points):
    """Point-to-point speeds in px per ms."""
    out = []
    for i in range(len(points) - 1):
        dt = points[i + 1][0] - points[i][0]
        if dt > 0:
            out.append(_dist(points[i][1], points[i][2], points[i + 1][1], points[i + 1][2]) / dt)
    return out


# ---------------------------------------------------------------- 1. pointer pattern task

def pointer_task_features(data):
    """Turns one pattern task into features. Returns (device, features, error)."""
    try:
        device = device_name(data.get("device"))
        targets = data.get("targets") or []
        drag = data.get("drag") or {}

        if len(targets) != POINTER_TARGETS:
            return None, None, f"Please complete all {POINTER_TARGETS} targets."

        reactions, presses, offsets = [], [], []
        speeds, peaks, straightness = [], [], []

        for t in targets:
            shown, down, up = float(t["shown"]), float(t["down"]), float(t["up"])
            if not (shown <= down < up) or down - shown > 10000 or up - down > 3000:
                return None, None, "A click took too long. Please repeat the task."
            reactions.append(down - shown)
            presses.append(up - down)
            r = max(float(t["r"]), 1.0)
            offsets.append(_dist(float(t["downX"]), float(t["downY"]), float(t["cx"]), float(t["cy"])) / r)

            if device == "mouse":
                path = _clean_points(t.get("path"))
                if len(path) >= 3:
                    length = _path_length(path)
                    duration = path[-1][0] - path[0][0]
                    if length > 5 and duration > 0:
                        speeds.append(length / duration)
                        peaks.append(max(_speeds(path) or [0]))
                        straightness.append(_dist(path[0][1], path[0][2], path[-1][1], path[-1][2]) / length)

        dpath = _clean_points(drag.get("path"))
        if len(dpath) < 3:
            return None, None, "Please drag the slider all the way to the end."
        d_len = _path_length(dpath)
        d_dur = dpath[-1][0] - dpath[0][0]
        if d_dur <= 0 or d_len < 20:
            return None, None, "Please drag the slider all the way to the end."
        d_speeds = _speeds(dpath)

        features = {
            "reaction_mean": float(np.mean(reactions)),
            "reaction_std": float(np.std(reactions)),
            "press_mean": float(np.mean(presses)),
            "press_std": float(np.std(presses)),
            "offset_mean": float(np.mean(offsets)),
            "drag_duration": float(d_dur),
            "drag_speed": float(d_len / d_dur),
            "drag_straightness": float(abs(dpath[-1][1] - dpath[0][1]) / d_len),
            "drag_speed_cv": float(np.std(d_speeds) / (np.mean(d_speeds) + 1e-9)),
        }

        if device == "mouse":
            if len(speeds) < POINTER_TARGETS // 2:
                return None, None, "Move the mouse to each target (don't keep the pointer still)."
            features.update({
                "move_speed_mean": float(np.mean(speeds)),
                "move_peak_mean": float(np.mean(peaks)),
                "straightness_mean": float(np.mean(straightness)),
            })

        return device, {k: round(v, 5) for k, v in features.items()}, None

    except (KeyError, TypeError, ValueError):
        return None, None, "Invalid pointer data. Please repeat the task."


def fit_named_profile(samples, names, min_spread):
    """Average + usual variation for each named feature (needs >= 2 samples)."""
    X = np.array([[s[n] for n in names] for s in samples], dtype=float)
    mean = X.mean(axis=0)
    spread = np.abs(X - mean).mean(axis=0)
    spread = np.maximum(spread, np.maximum(min_spread * np.abs(mean), 1e-3))
    return {"names": names, "mean": mean, "spread": spread, "samples_used": len(samples)}


def compare_to_profile(features, profile, limit):
    """Returns (ratio, top_reasons). ratio <= 1 = normal for this user."""
    names = [n for n in profile["names"] if features.get(n) is not None]
    if not names:
        return None, []
    index = [profile["names"].index(n) for n in names]
    values = np.array([features[n] for n in names], dtype=float)
    mean = np.array(profile["mean"], dtype=float)[index]
    spread = np.array(profile["spread"], dtype=float)[index]
    scaled = np.abs(values - mean) / spread
    ratio = float(np.mean(scaled)) / limit

    # The 2 features that differ most, in plain words
    order = np.argsort(scaled)[::-1][:2]
    reasons = []
    for i in order:
        if scaled[i] > 2.5:
            direction = "higher" if values[i] > mean[i] else "lower"
            reasons.append(f"{FEATURE_LABELS.get(names[i], names[i])} {direction} than usual")
    return ratio, reasons


# ---------------------------------------------------------------- 2. session windows

def session_window_features(data):
    """Summarises ~10 s of free use of the bank pages. Returns (device, features) or (None, None)."""
    try:
        device = device_name(data.get("device"))
        features = {}

        if device == "mouse":
            moves = _clean_points(data.get("moves"), limit=3000)
            # split into movement segments at pauses longer than 150 ms
            segments, current = [], []
            for p in moves:
                if current and p[0] - current[-1][0] > 150:
                    segments.append(current)
                    current = []
                current.append(p)
            if current:
                segments.append(current)
            segments = [s for s in segments if len(s) >= 4 and _path_length(s) > 20]

            if len(segments) >= 3:
                seg_speed, seg_straight, seg_dur = [], [], []
                turns = 0
                total_len = 0.0
                for s in segments:
                    length = _path_length(s)
                    duration = s[-1][0] - s[0][0]
                    if duration <= 0:
                        continue
                    seg_speed.append(length / duration)
                    seg_dur.append(duration)
                    seg_straight.append(_dist(s[0][1], s[0][2], s[-1][1], s[-1][2]) / length)
                    total_len += length
                    for i in range(1, len(s) - 1):
                        a1 = math.atan2(s[i][2] - s[i - 1][2], s[i][1] - s[i - 1][1])
                        a2 = math.atan2(s[i + 1][2] - s[i][2], s[i + 1][1] - s[i][1])
                        turn = abs((a2 - a1 + math.pi) % (2 * math.pi) - math.pi)
                        if turn > math.pi / 4:
                            turns += 1
                all_speeds = [v for s in segments for v in _speeds(s)]
                if seg_speed and all_speeds:
                    features.update({
                        "speed_median": float(np.median(seg_speed)),
                        "speed_p90": float(np.percentile(all_speeds, 90)),
                        "straightness_median": float(np.median(seg_straight)),
                        "segment_duration_median": float(np.median(seg_dur)),
                        "direction_changes": float(turns / max(total_len / 100, 1)),
                    })
            clicks = [(float(c[0]), float(c[1])) for c in (data.get("clicks") or [])[:200]]
            presses = [u - d for d, u in clicks if 0 < u - d < 3000]
            if len(presses) >= 2:
                features["click_press_mean"] = float(np.mean(presses))

        else:
            strokes = data.get("strokes") or []
            taps, swipe_speed, swipe_dur, swipe_straight = [], [], [], []
            for s in strokes[:200]:
                path = _clean_points(s.get("path"), limit=500)
                if len(path) < 1:
                    continue
                duration = path[-1][0] - path[0][0]
                length = _path_length(path)
                if length < 10 and 0 < duration < 3000:
                    taps.append(duration)
                elif length >= 30 and duration > 0:
                    swipe_speed.append(length / duration)
                    swipe_dur.append(duration)
                    swipe_straight.append(_dist(path[0][1], path[0][2], path[-1][1], path[-1][2]) / length)
            if len(taps) >= 2:
                features["tap_press_mean"] = float(np.mean(taps))
            if len(swipe_speed) >= 2:
                features.update({
                    "swipe_speed_median": float(np.median(swipe_speed)),
                    "swipe_duration_median": float(np.median(swipe_dur)),
                    "swipe_straightness_median": float(np.median(swipe_straight)),
                })

        keys = [(float(k[0]), float(k[1])) for k in (data.get("keys") or [])[:400]]
        keys = [k for k in keys if 0 < k[1] - k[0] < 2000]
        if len(keys) >= 8:
            keys.sort()
            dwell = [u - d for d, u in keys]
            flight = [keys[i + 1][0] - keys[i][1] for i in range(len(keys) - 1)
                      if -500 < keys[i + 1][0] - keys[i][1] < 1500]
            features["key_dwell_median"] = float(np.median(dwell))
            if flight:
                features["key_flight_median"] = float(np.median(flight))

        if not features:
            return device, None
        return device, {k: round(v, 5) for k, v in features.items()}

    except (KeyError, TypeError, ValueError):
        return None, None


POINTER_WINDOW_FEATURES = {
    "mouse": ["speed_median", "speed_p90", "straightness_median", "segment_duration_median",
              "direction_changes", "click_press_mean"],
    "touch": ["tap_press_mean", "swipe_speed_median", "swipe_duration_median", "swipe_straightness_median"],
}
KEY_WINDOW_FEATURES = ["key_dwell_median", "key_flight_median"]


def fit_window_baseline(windows, names):
    """Baseline from earlier normal windows; a feature needs >= 4 values to be used."""
    usable, mean, spread = [], [], []
    for n in names:
        values = np.array([w[n] for w in windows if w.get(n) is not None], dtype=float)
        if len(values) >= 4:
            m = values.mean()
            s = max(np.abs(values - m).mean(), SESSION_MIN_SPREAD * abs(m), 1e-3)
            usable.append(n)
            mean.append(m)
            spread.append(s)
    if not usable:
        return None
    return {"names": usable, "mean": mean, "spread": spread}


def personal_window_limit(windows, names):
    """How far this user's OWN normal windows usually are from their baseline
    (leave-one-out). The limit = that typical distance + 3 standard deviations,
    kept between 0.5 and 2.0. This adapts to people who are naturally more or
    less consistent."""
    scores = []
    for i in range(len(windows)):
        others = windows[:i] + windows[i + 1:]
        base = fit_window_baseline(others, names)
        if base:
            ratio, _ = compare_to_profile(windows[i], base, 1.0)
            if ratio is not None:
                scores.append(ratio)
    if len(scores) < 4:
        return SESSION_LIMIT
    return float(np.clip(np.mean(scores) + 3 * np.std(scores), 0.5, SESSION_LIMIT))


def combine(ratios):
    """R = 0.40 K + 0.35 M + 0.25 T over the signals that are available.
    A missing signal is left out and the weights are re-normalised
    (missing data is never treated as 'zero risk')."""
    available = {k: v for k, v in ratios.items() if v is not None}
    if not available:
        return None
    total = sum(WEIGHTS[k] for k in available)
    return sum(WEIGHTS[k] * v for k, v in available.items()) / total


def match_percent(ratio):
    """Readable 'match' score for one signal: 100% = identical, 60% = at the limit."""
    if ratio is None:
        return None
    return int(round(max(0.0, 100 - ratio * 40)))
