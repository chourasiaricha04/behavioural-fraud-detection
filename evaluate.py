"""
Evaluates the project's keystroke detector on the public CMU benchmark dataset.

Dataset: Killourhy & Maxion (2009), "Comparing Anomaly-Detection Algorithms for
Keystroke Dynamics". 51 people each typed the password ".tie5Roanl" 400 times
over 8 sessions. https://www.cs.cmu.edu/~keystroke/

The script uses the SAME detector code as the web app (imported from app.py):
  - fit_profile()  -> per-key average + per-key normal variation
  - distance()     -> Scaled Manhattan distance
  - the same distance limit, speed check and ALLOW / VERIFY / ALERT rules

Run (from the Fraud-Detection folder, with the venv active):
    pip install pandas matplotlib
    python evaluate.py

Outputs go to the results/ folder.
"""

import os
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from app import (ALERT_LEVEL, DISTANCE_LIMIT, SPEED_TOLERANCE,
                 distance, fit_profile)

DATA_FILE = os.path.join("data", "DSL-StrongPasswordData.csv")
DATA_URLS = [
    "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv",
    "https://raw.githubusercontent.com/njanakiev/keystroke-biometrics/master/data/DSL-StrongPasswordData.csv",
]
RESULTS_DIR = "results"
IMPOSTOR_REPS = 5   # first 5 attempts of every other person (standard protocol)


# ---------------------------------------------------------------- data

def load_dataset():
    if not os.path.exists(DATA_FILE):
        os.makedirs("data", exist_ok=True)
        for url in DATA_URLS:
            try:
                print("Downloading dataset from", url)
                urllib.request.urlretrieve(url, DATA_FILE)
                break
            except Exception as error:
                print("  failed:", error)
        else:
            raise SystemExit("Could not download the dataset. Download it manually into " + DATA_FILE)

    df = pd.read_csv(DATA_FILE)

    # Same features as the web app: hold (dwell) times + up-down (flight) times.
    hold_cols = [c for c in df.columns if c.startswith("H.")]
    flight_cols = [c for c in df.columns if c.startswith("UD.")]
    features = df[hold_cols + flight_cols].to_numpy(dtype=float) * 1000  # seconds -> ms

    # Total typing time = all hold times + all gaps (same as in the web app)
    durations = df[hold_cols].sum(axis=1).to_numpy() * 1000 + df[flight_cols].sum(axis=1).to_numpy() * 1000

    return df["subject"].to_numpy(), features, durations, len(hold_cols), len(flight_cols)


def summary_features(X, D, n_hold):
    """The 8 'average' features the FIRST version of the app used."""
    H, F = X[:, :n_hold], X[:, n_hold:]
    return np.column_stack([
        H.mean(1), H.std(1), np.median(H, 1),
        F.mean(1), F.std(1), np.median(F, 1),
        D, (n_hold - 1) * 60000 / D,
    ])


# ---------------------------------------------------------------- detector (same rules as app.py)

def build_profile(train_vectors, train_durations):
    mean, spread = fit_profile(train_vectors)
    return {"mean": mean, "spread": spread,
            "usual_duration": float(np.median(train_durations))}


def decide(profile, vector, duration, limit=DISTANCE_LIMIT, speed_tolerance=SPEED_TOLERANCE):
    """Exactly the app's decision rule."""
    rhythm_ratio = distance(vector, profile["mean"], profile["spread"]) / limit
    speed_ratio = abs(np.log(duration / profile["usual_duration"])) / np.log(speed_tolerance)
    ratio = max(rhythm_ratio, speed_ratio)
    if ratio <= 1:
        return "ALLOW"
    if ratio <= ALERT_LEVEL:
        return "VERIFY"
    return "ALERT"


def equal_error_rate(genuine_scores, impostor_scores):
    """Finds the threshold where FAR = FRR (lower EER = better detector)."""
    thresholds = np.sort(np.concatenate([genuine_scores, impostor_scores]))
    best = (1.0, None)
    for t in thresholds:
        frr = np.mean(genuine_scores > t)     # real user rejected
        far = np.mean(impostor_scores <= t)   # impostor accepted
        gap = abs(far - frr)
        if gap < best[0]:
            best = (gap, (far + frr) / 2)
    return best[1]


# ---------------------------------------------------------------- experiments

def run(subjects, X, D, train_slice, label):
    """train_slice: which of each person's 400 attempts are used for enrollment."""
    rows = []
    all_genuine, all_impostor = [], []

    for person in np.unique(subjects):
        own = np.where(subjects == person)[0]
        train_idx = own[train_slice]
        genuine_idx = own[200:]                      # sessions 5-8 (later days)
        impostor_idx = np.concatenate([
            np.where(subjects == other)[0][:IMPOSTOR_REPS]
            for other in np.unique(subjects) if other != person
        ])

        profile = build_profile([X[i] for i in train_idx], D[train_idx])

        # Raw rhythm scores (for the EER, as in the original paper)
        g_scores = np.array([distance(X[i], profile["mean"], profile["spread"]) for i in genuine_idx])
        i_scores = np.array([distance(X[i], profile["mean"], profile["spread"]) for i in impostor_idx])
        eer = equal_error_rate(g_scores, i_scores)

        # The app's real decisions (distance limit + speed check)
        g_dec = [decide(profile, X[i], D[i]) for i in genuine_idx]
        i_dec = [decide(profile, X[i], D[i]) for i in impostor_idx]

        rows.append({
            "subject": person,
            "EER": eer,
            "FRR (real user flagged)": np.mean([d != "ALLOW" for d in g_dec]),
            "Real user hard ALERT": np.mean([d == "ALERT" for d in g_dec]),
            "FAR (impostor allowed)": np.mean([d == "ALLOW" for d in i_dec]),
            "Impostor ALERT": np.mean([d == "ALERT" for d in i_dec]),
        })

        all_genuine.append(g_scores)
        all_impostor.append(i_scores)

    per_user = pd.DataFrame(rows)
    summary = per_user.drop(columns="subject").mean().to_dict()
    summary["EER std"] = per_user["EER"].std()
    summary["setting"] = label
    return per_user, summary, np.concatenate(all_genuine), np.concatenate(all_impostor)


# ---------------------------------------------------------------- chart

def plot_error_curves(genuine, impostor, path, title):
    """FAR and FRR as the decision limit moves. The crossing point is the EER."""
    limits = np.linspace(0, 5, 501)
    far = [np.mean(impostor <= t) * 100 for t in limits]
    frr = [np.mean(genuine > t) * 100 for t in limits]
    eer_i = int(np.argmin(np.abs(np.array(far) - np.array(frr))))

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")

    ax.plot(limits, far, color="#2a78d6", linewidth=2, label="FAR – impostor allowed")
    ax.plot(limits, frr, color="#eb6834", linewidth=2, label="FRR – real user flagged")

    ax.axvline(DISTANCE_LIMIT, color="#52514e", linestyle="--", linewidth=1)
    ax.text(DISTANCE_LIMIT + 0.06, 92, f"App's limit ({DISTANCE_LIMIT})", color="#52514e", fontsize=9)
    ax.plot(limits[eer_i], far[eer_i], "o", markersize=8, color="#0b0b0b",
            markeredgecolor="#fcfcfb", markeredgewidth=2, zorder=5)
    ax.annotate(f"EER ≈ {far[eer_i]:.1f}%\n(one limit for all users)", (limits[eer_i], far[eer_i]),
                xytext=(14, 14), textcoords="offset points", fontsize=10, color="#0b0b0b")

    ax.set_xlabel("Distance limit (Scaled Manhattan)", color="#52514e")
    ax.set_ylabel("Error rate (%)", color="#52514e")
    ax.set_title(title, loc="left", fontsize=12, color="#0b0b0b")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 5)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors="#52514e", length=0)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.88))

    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def confusion_metrics(subjects, X, D):
    """Confusion matrix for the app's real decisions (5 enrollment samples).
    Positive class = impostor / fraud. 'Flagged' = VERIFY or ALERT."""
    people = np.unique(subjects)
    tp = fn = fp = tn = 0
    for person in people:
        own = np.where(subjects == person)[0]
        profile = build_profile([X[i] for i in own[195:200]], D[own[195:200]])
        impostors = np.concatenate([np.where(subjects == o)[0][:IMPOSTOR_REPS] for o in people if o != person])
        for i in own[200:]:
            if decide(profile, X[i], D[i]) == "ALLOW":
                tn += 1
            else:
                fp += 1
        for i in impostors:
            if decide(profile, X[i], D[i]) == "ALLOW":
                fn += 1
            else:
                tp += 1

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return {
        "TP (impostor flagged)": tp, "FN (impostor allowed)": fn,
        "FP (real user flagged)": fp, "TN (real user allowed)": tn,
        "Accuracy": (tp + tn) / (tp + tn + fp + fn),
        "Precision": precision,
        "Recall (detection rate)": recall,
        "F1 score": 2 * precision * recall / (precision + recall),
        "FAR": fn / (tp + fn),
        "FRR": fp / (fp + tn),
    }


def plot_confusion(m, path):
    cells = np.array([[m["TN (real user allowed)"], m["FP (real user flagged)"]],
                      [m["FN (impostor allowed)"], m["TP (impostor flagged)"]]])
    shares = cells / cells.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for r in range(2):
        for c in range(2):
            ink = "#ffffff" if shares[r, c] > 0.55 else "#0b0b0b"
            ax.text(c, r, f"{cells[r, c]:,}\n({shares[r, c] * 100:.1f}%)",
                    ha="center", va="center", fontsize=12, color=ink)
    ax.set_xticks([0, 1], ["ALLOW", "Flagged\n(VERIFY / ALERT)"])
    ax.set_yticks([0, 1], ["Real user", "Impostor"])
    ax.set_xlabel("System decision", color="#52514e")
    ax.set_ylabel("Who was actually typing", color="#52514e")
    ax.set_title("Confusion matrix – 51 people, 5 enrollment samples", loc="left", fontsize=11)
    ax.tick_params(length=0, colors="#52514e")
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def isolation_forest_scores(train, genuine, impostor, augment):
    """Isolation Forest (the model in the original project plan) for comparison."""
    data = train
    if augment:  # small random copies, as the first version of the app did
        rng = np.random.default_rng(42)
        spread = np.maximum(train.std(0), np.abs(train.mean(0)) * 0.08)
        data = np.vstack([train] + [train + rng.normal(0, spread * 0.5, train.shape) for _ in range(40)])
    scaler = StandardScaler().fit(data)
    model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42).fit(scaler.transform(data))
    # higher = more unusual
    return -model.decision_function(scaler.transform(genuine)), -model.decision_function(scaler.transform(impostor))


def model_comparison(subjects, X, D, n_hold):
    """Compares detectors fairly with EER and ROC-AUC (both independent of any threshold)."""
    people = np.unique(subjects)
    A = summary_features(X, D, n_hold)
    models = {
        "Isolation Forest – 8 average features (first app version)": [],
        "Isolation Forest – per-key timings": [],
        "Isolation Forest – per-key timings + augmentation": [],
        "Random Forest – per-key timings (needs impostor examples)": [],
        "Scaled Manhattan – per-key timings (final app)": [],
    }
    aucs = {k: [] for k in models}

    for person in people:
        own = np.where(subjects == person)[0]
        train, genuine = own[195:200], own[200:]
        impostors = np.concatenate([np.where(subjects == o)[0][:IMPOSTOR_REPS] for o in people if o != person])

        results = {
            "Isolation Forest – 8 average features (first app version)":
                isolation_forest_scores(A[train], A[genuine], A[impostors], augment=True),
            "Isolation Forest – per-key timings":
                isolation_forest_scores(X[train], X[genuine], X[impostors], augment=False),
            "Isolation Forest – per-key timings + augmentation":
                isolation_forest_scores(X[train], X[genuine], X[impostors], augment=True),
        }
        # Random Forest is supervised: it also needs examples of OTHER people.
        # It gets reps 11-15 of every other person (never the ones used as test impostors).
        others_train = np.concatenate([np.where(subjects == o)[0][10:15] for o in people if o != person])
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
        rf.fit(np.vstack([X[train], X[others_train]]), np.r_[np.zeros(len(train)), np.ones(len(others_train))])
        results["Random Forest – per-key timings (needs impostor examples)"] = (
            rf.predict_proba(X[genuine])[:, 1], rf.predict_proba(X[impostors])[:, 1])

        mean, spread = fit_profile([X[i] for i in train])
        results["Scaled Manhattan – per-key timings (final app)"] = (
            np.array([distance(X[i], mean, spread) for i in genuine]),
            np.array([distance(X[i], mean, spread) for i in impostors]),
        )

        for name, (g, imp) in results.items():
            models[name].append(equal_error_rate(g, imp))
            labels = np.r_[np.zeros(len(g)), np.ones(len(imp))]
            aucs[name].append(roc_auc_score(labels, np.r_[g, imp]))

    return pd.DataFrame({
        "Model": list(models),
        "EER (lower is better)": [f"{np.mean(v) * 100:.1f}%" for v in models.values()],
        "ROC-AUC (higher is better)": [f"{np.mean(v):.3f}" for v in aucs.values()],
    })


def plot_comparison(table, path):
    names = ["IF – 8 averages\n(first version)", "IF – per-key", "IF – per-key\n+ augmentation",
             "Random Forest\n(needs impostor data)", "Scaled Manhattan\n(final app)"]
    values = [float(v.rstrip("%")) for v in table["EER (lower is better)"]]

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    colors = ["#c3c2b7"] * 4 + ["#2a78d6"]
    bars = ax.barh(names[::-1], values[::-1], color=colors[::-1], height=0.55)
    for bar, v in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%",
                va="center", fontsize=10, color="#0b0b0b")
    ax.set_xlabel("Equal error rate (%) – lower is better", color="#52514e")
    ax.set_title("Model comparison on the CMU dataset (5 enrollment samples)", loc="left", fontsize=11)
    ax.set_xlim(0, max(values) * 1.2)
    ax.grid(axis="x", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors="#52514e", length=0)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def exploratory_analysis(subjects, X, D, n_hold, path_prefix):
    """Dataset analysis for the report: summary table + two charts."""
    df = pd.DataFrame({"subject": subjects, "hold_mean_ms": X[:, :n_hold].mean(1),
                       "flight_mean_ms": X[:, n_hold:].mean(1), "duration_ms": D})
    summary = {
        "people": int(df.subject.nunique()),
        "attempts": int(len(df)),
        "attempts per person": int(df.groupby("subject").size().iloc[0]),
        "timing features per attempt": int(X.shape[1]),
        "missing values": int(np.isnan(X).sum()),
        "mean hold time (ms)": round(float(df.hold_mean_ms.mean()), 1),
        "mean flight time (ms)": round(float(df.flight_mean_ms.mean()), 1),
        "mean typing time (ms)": round(float(df.duration_ms.mean()), 1),
    }
    pd.Series(summary).to_csv(path_prefix + "summary.csv", header=["value"])

    # 1. Each person has their own typing speed
    order = df.groupby("subject").duration_ms.median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.boxplot([df.loc[df.subject == s_, "duration_ms"] / 1000 for s_ in order], showfliers=False,
               patch_artist=True, boxprops=dict(facecolor="#c9dbf3", color="#2a78d6"),
               medianprops=dict(color="#0b0b0b"), whiskerprops=dict(color="#94a3b8"), capprops=dict(color="#94a3b8"))
    ax.set_xticks([])
    ax.set_xlabel("51 people, sorted by median typing time", color="#52514e")
    ax.set_ylabel("Time to type the password (s)", color="#52514e")
    ax.set_title("Every person types at their own speed – the basis of behavioural identification", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path_prefix + "typing_time_per_person.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Hold vs flight time (each dot = one person's average)
    means = df.groupby("subject")[["hold_mean_ms", "flight_mean_ms"]].mean()
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.scatter(means.hold_mean_ms, means.flight_mean_ms, s=40, color="#2a78d6", edgecolor="#fcfcfb", linewidth=1.5)
    ax.set_xlabel("Average key hold time (ms)", color="#52514e")
    ax.set_ylabel("Average gap between keys (ms)", color="#52514e")
    ax.set_title("Each dot is one person: typing habits differ widely", loc="left", fontsize=11)
    ax.grid(color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path_prefix + "hold_vs_flight.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return summary


def tradeoff_table(subjects, X, D):
    """Security vs convenience: how the error rates change with the distance limit."""
    people = np.unique(subjects)
    cache = []
    for person in people:
        own = np.where(subjects == person)[0]
        profile = build_profile([X[i] for i in own[195:200]], D[own[195:200]])
        impostors = np.concatenate([np.where(subjects == o)[0][:IMPOSTOR_REPS] for o in people if o != person])
        cache.append((profile, own[200:], impostors))

    rows = []
    for limit in (1.25, 1.5, 1.75, 2.0, 2.5):
        frr, far = [], []
        for profile, genuine, impostors in cache:
            frr.append(np.mean([decide(profile, X[i], D[i], limit) != "ALLOW" for i in genuine]))
            far.append(np.mean([decide(profile, X[i], D[i], limit) == "ALLOW" for i in impostors]))
        rows.append({"Distance limit": limit,
                     "FAR (impostor allowed)": f"{np.mean(far) * 100:.1f}%",
                     "FRR (real user flagged)": f"{np.mean(frr) * 100:.1f}%",
                     "Used in app": "<-- yes" if limit == DISTANCE_LIMIT else ""})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    subjects, X, D, n_hold, n_flight = load_dataset()
    print(f"Loaded {len(np.unique(subjects))} people x 400 attempts, {n_hold + n_flight} timing features each.\n")

    print("================ DATASET ANALYSIS ================")
    for key, value in exploratory_analysis(subjects, X, D, n_hold, os.path.join(RESULTS_DIR, "eda_")).items():
        print(f"  {key:28s} {value}")
    print()

    experiments = [
        # Like the web app: only 5 enrollment samples (practised attempts, end of session 4)
        (slice(195, 200), "5 enrollment samples (same as the web app)"),
        # Standard benchmark setting from the paper
        (slice(0, 200), "200 enrollment samples (benchmark protocol)"),
    ]

    summaries = []
    for train_slice, label in experiments:
        print("Running:", label)
        per_user, summary, g, i = run(subjects, X, D, train_slice, label)
        summaries.append(summary)
        tag = "5_samples" if "5 enrollment" in label else "200_samples"
        per_user.to_csv(os.path.join(RESULTS_DIR, f"per_user_{tag}.csv"), index=False)
        plot_error_curves(g, i, os.path.join(RESULTS_DIR, f"error_curve_{tag}.png"),
                          f"FAR vs FRR – {label}")

    table = pd.DataFrame(summaries).set_index("setting")
    table = table.rename(columns={"EER": "EER (best limit per user)"})
    table = table[["EER (best limit per user)", "EER std", "FAR (impostor allowed)", "Impostor ALERT",
                   "FRR (real user flagged)", "Real user hard ALERT"]]
    # The app's limit is tuned for 5-sample enrollment, so for the 200-sample
    # benchmark row only the EER (threshold-free) is meaningful.
    bench = "200 enrollment samples (benchmark protocol)"
    table.loc[bench, table.columns[2:]] = np.nan
    table.to_csv(os.path.join(RESULTS_DIR, "summary.csv"))

    pd.set_option("display.width", 200)
    print("\n================ RESULTS (averaged over 51 people) ================")
    print((table * 100).round(1).apply(lambda col: col.map(lambda v: "–" if pd.isna(v) else f"{v}%")).to_string())
    print("\n================ SECURITY vs CONVENIENCE (5 enrollment samples) ================")
    trade = tradeoff_table(subjects, X, D)
    trade.to_csv(os.path.join(RESULTS_DIR, "tradeoff.csv"), index=False)
    print(trade.to_string(index=False))

    print("\n================ CONFUSION MATRIX & CLASSIFICATION METRICS ================")
    print("(positive class = impostor; 'flagged' = VERIFY or ALERT; app settings, 5 samples)")
    cm = confusion_metrics(subjects, X, D)
    plot_confusion(cm, os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    pd.Series(cm).to_csv(os.path.join(RESULTS_DIR, "classification_metrics.csv"), header=["value"])
    for key, value in cm.items():
        print(f"  {key:26s} {value:,}" if isinstance(value, (int, np.integer)) else f"  {key:26s} {value * 100:.1f}%")

    print("\n================ MODEL COMPARISON (5 enrollment samples) ================")
    print("(Random Forest also gets 5 attempts of every other person as impostor examples.")
    print(" A real bank has no examples of an unknown attacker, so it is shown for reference.)")
    comparison = model_comparison(subjects, X, D, n_hold)
    comparison.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)
    plot_comparison(comparison, os.path.join(RESULTS_DIR, "model_comparison.png"))
    print(comparison.to_string(index=False))

    # Latency: time to score one login with the app's detector
    profile = build_profile([X[i] for i in range(195, 200)], D[195:200])
    start = time.perf_counter()
    for i in range(1000):
        decide(profile, X[i], D[i])
    latency_ms = (time.perf_counter() - start) * 1000 / 1000
    print(f"\nDetection latency: {latency_ms:.3f} ms per check (detector only, on this computer)")

    print("\nPublished result for Scaled Manhattan on this dataset: EER ≈ 9.6% (Killourhy & Maxion, 2009)")
    print("Files saved in the results/ folder.")


if __name__ == "__main__":
    main()
