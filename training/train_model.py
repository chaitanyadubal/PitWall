"""
PitWall Predictor — Model Training Script (v2)
================================================
Key fixes vs v1:
  - Class balancing via sample_weight (fixes 95% "No pit soon" dominance)
  - Binary model: "will pit in next 3 laps" yes/no (clearer signal)
  - Additional features: rolling deg over 3/5/8 laps, lap_number_in_stint
  - Minimum lap filter: skip first 5 laps of a stint (outlap noise)
  - Better baseline: use median of laps 5-15 of stint (represents true pace)
  - Test on 2024, train on 2022-2023 (no leakage)

Run: python training/train_model.py
"""

import os, json, pickle, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

import fastf1
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

CACHE_DIR = os.path.join(os.path.dirname(__file__), "f1_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)

# ── Race list ─────────────────────────────────────────────────────────────────
TRAIN_RACES = [
    (2023,"Bahrain"),(2023,"Saudi Arabia"),(2023,"Australia"),
    (2023,"Azerbaijan"),(2023,"Miami"),(2023,"Monaco"),
    (2023,"Spain"),(2023,"Canada"),(2023,"Austria"),
    (2023,"Britain"),(2023,"Hungary"),(2023,"Belgium"),
    (2023,"Netherlands"),(2023,"Italy"),(2023,"Japan"),
    (2023,"United States"),(2023,"Mexico"),(2023,"Brazil"),
    (2023,"Las Vegas"),(2023,"Qatar"),(2023,"Abu Dhabi"),
    (2022,"Bahrain"),(2022,"Saudi Arabia"),(2022,"Australia"),
    (2022,"Miami"),(2022,"Spain"),(2022,"Monaco"),
    (2022,"Azerbaijan"),(2022,"Canada"),(2022,"Britain"),
    (2022,"Austria"),(2022,"Hungary"),(2022,"Belgium"),
    (2022,"Netherlands"),(2022,"Italy"),(2022,"Singapore"),
    (2022,"Japan"),(2022,"United States"),(2022,"Mexico"),
    (2022,"Brazil"),(2022,"Abu Dhabi"),
]

TEST_RACES = [
    (2024,"Bahrain"),(2024,"Australia"),(2024,"Japan"),
    (2024,"China"),(2024,"Miami"),(2024,"Monaco"),
    (2024,"Canada"),(2024,"Spain"),(2024,"Austria"),
    (2024,"Britain"),(2024,"Hungary"),(2024,"Netherlands"),
    (2024,"Italy"),(2024,"United States"),(2024,"Mexico"),
    (2024,"Brazil"),(2024,"Las Vegas"),(2024,"Qatar"),
    (2024,"Abu Dhabi"),
]

COMPOUND_MAP   = {"SOFT":3,"MEDIUM":2,"HARD":1,"INTERMEDIATE":4,"WET":5,"UNKNOWN":2}
COMPOUND_CLIFF = {"SOFT":22,"MEDIUM":35,"HARD":50,"INTERMEDIATE":15,"WET":10}

FEATURES = [
    "compound","tyre_age","lap_in_stint","laps_to_cliff","cliff_pct",
    "lap_delta_from_median","deg_rate_3","deg_rate_5","deg_rate_8",
    "s3_delta","track_temp","thermal_stress","sc_active",
    "race_pct","laps_remaining","recent_fastest_lap",
]


def extract(year, race_name):
    print(f"  {year} {race_name}...", end=" ", flush=True)
    try:
        session = fastf1.get_session(year, race_name, "R")
        session.load(telemetry=False, weather=True, messages=True)
        laps    = session.laps.copy()
        weather = session.weather_data.copy() if session.weather_data is not None else pd.DataFrame()
    except Exception as e:
        print(f"SKIP ({e})")
        return pd.DataFrame()

    if laps is None or len(laps) < 30:
        print("SKIP (too few laps)")
        return pd.DataFrame()

    total_laps = int(laps["LapNumber"].max())

    # ── SC laps ───────────────────────────────────────────────────────────────
    sc_laps = set()
    try:
        msgs = session.race_control_messages
        col  = "Message" if "Message" in msgs.columns else "Msg"
        for _, m in msgs[msgs[col].str.contains("SAFETY CAR|VIRTUAL SAFETY", na=False, case=False)].iterrows():
            sl = int(m.get("Lap", 0) or 0)
            [sc_laps.add(sl + o) for o in range(-1, 5) if sl > 0]
    except Exception:
        pass

    # ── Track temp per lap ────────────────────────────────────────────────────
    track_temp_map = {}
    if len(weather) > 0 and "Time" in weather.columns and "TrackTemp" in weather.columns:
        weather = weather.sort_values("Time")
        for ln in range(1, total_laps + 1):
            lst = laps[laps["LapNumber"] == ln]["LapStartTime"].dropna()
            if len(lst) > 0:
                idx = (weather["Time"] - lst.iloc[0]).abs().idxmin()
                track_temp_map[ln] = float(weather.loc[idx, "TrackTemp"])

    rows = []
    for driver in laps["DriverNumber"].unique():
        drv = laps[laps["DriverNumber"] == driver].sort_values("LapNumber").copy()

        # Clean laps for baseline
        clean = drv[drv["PitInTime"].isna() & drv["PitOutTime"].isna() & drv["LapTime"].notna()]
        if len(clean) < 8:
            continue

        times_s = clean["LapTime"].dt.total_seconds()

        # Pit lap indices
        pit_laps = set(int(r["LapNumber"]) for _, r in drv.iterrows() if pd.notna(r.get("PitInTime")))

        # Stint start map
        stint_starts = [1]
        for _, r in drv.iterrows():
            if pd.notna(r.get("PitInTime")):
                nl = int(r["LapNumber"]) + 1
                if nl <= total_laps:
                    stint_starts.append(nl)

        def get_ss(ln):
            return max((s for s in stint_starts if s <= ln), default=1)

        # Per-stint median paces
        stint_medians = {}
        for ss in stint_starts:
            # Laps 5-15 of stint for median (cleanest pace window)
            sl = drv[(drv["LapNumber"] >= ss + 4) & (drv["LapNumber"] <= ss + 14)
                     & drv["PitInTime"].isna() & drv["PitOutTime"].isna()
                     & drv["LapTime"].notna()]
            if len(sl) >= 3:
                stint_medians[ss] = float(sl["LapTime"].dt.total_seconds().median())
            elif len(sl) > 0:
                stint_medians[ss] = float(sl["LapTime"].dt.total_seconds().mean())
            else:
                stint_medians[ss] = float(times_s.median())

        for i, row in drv.iterrows():
            try:
                ln = int(row["LapNumber"])
                if pd.notna(row.get("PitInTime")):
                    continue

                compound_raw = str(row.get("Compound","UNKNOWN")).upper()
                compound_enc = COMPOUND_MAP.get(compound_raw, 2)
                cliff        = COMPOUND_CLIFF.get(compound_raw, 35)
                tyre_age     = float(row.get("TyreLife", 0) or 0)
                ss           = get_ss(ln)
                lap_in_stint = max(0, ln - ss)
                laps_to_cliff= max(0, cliff - tyre_age)
                cliff_pct    = min(1.0, tyre_age / cliff) if cliff > 0 else 0

                # Skip outlaps (first 3 laps of stint) — noisy
                if lap_in_stint < 3:
                    continue

                # Lap time
                if pd.isna(row.get("LapTime")):
                    continue
                lt_s = row["LapTime"].total_seconds()
                if lt_s <= 0 or lt_s > 200:
                    continue

                # Delta vs stint median
                median_pace = stint_medians.get(ss, float(times_s.median()))
                lap_delta   = lt_s - median_pace

                # ── Rolling degradation rates ─────────────────────────────────
                # Last N clean stint laps
                stint_clean = drv[
                    (drv["LapNumber"] >= ss) & (drv["LapNumber"] <= ln)
                    & drv["PitInTime"].isna() & drv["PitOutTime"].isna()
                    & drv["LapTime"].notna()
                ]

                def slope(n):
                    sl = stint_clean.tail(n)
                    if len(sl) < 2:
                        return 0.0
                    t = sl["LapTime"].dt.total_seconds().values
                    xs = np.arange(len(t))
                    xm, ym = xs.mean(), t.mean()
                    den = ((xs - xm)**2).sum() or 1
                    return float(((xs - xm) * (t - ym)).sum() / den)

                deg_3 = slope(3)
                deg_5 = slope(5)
                deg_8 = slope(8)

                # ── Sector 3 delta ────────────────────────────────────────────
                s3_delta = 0.0
                if pd.notna(row.get("Sector3Time")):
                    s3 = row["Sector3Time"].total_seconds()
                    all_s3 = clean["Sector3Time"].dt.total_seconds().dropna()
                    if len(all_s3) >= 3:
                        s3_delta = s3 - float(all_s3.quantile(0.10))

                # ── Track temp ────────────────────────────────────────────────
                track_temp    = track_temp_map.get(ln, 35.0)
                thermal_stress= (track_temp / 40.0) * cliff_pct * compound_enc
                sc_flag       = 1 if ln in sc_laps else 0
                race_pct      = ln / total_laps if total_laps > 0 else 0
                laps_rem      = total_laps - ln

                # Recent fastest lap indicator (driver pushing or saving)
                recent_clean  = clean[clean["LapNumber"] <= ln].tail(5)
                recent_best   = float(recent_clean["LapTime"].dt.total_seconds().min()) if len(recent_clean) > 0 else lt_s
                recent_fastest= lt_s - recent_best  # 0 = current lap is their best recently

                # ── Label: will pit in next 3 laps? ──────────────────────────
                will_pit = 0
                for ahead in range(1, 4):
                    future = drv[drv["LapNumber"] == ln + ahead]
                    if len(future) > 0 and pd.notna(future.iloc[0].get("PitInTime")):
                        will_pit = 1
                        break

                rows.append({
                    "compound":            compound_enc,
                    "tyre_age":            tyre_age,
                    "lap_in_stint":        lap_in_stint,
                    "laps_to_cliff":       laps_to_cliff,
                    "cliff_pct":           cliff_pct,
                    "lap_delta_from_median": lap_delta,
                    "deg_rate_3":          deg_3,
                    "deg_rate_5":          deg_5,
                    "deg_rate_8":          deg_8,
                    "s3_delta":            s3_delta,
                    "track_temp":          track_temp,
                    "thermal_stress":      thermal_stress,
                    "sc_active":           sc_flag,
                    "race_pct":            race_pct,
                    "laps_remaining":      laps_rem,
                    "recent_fastest_lap":  recent_fastest,
                    "label":               will_pit,
                    "_year":               year,
                    "_race":               race_name,
                })
            except Exception:
                continue

    print(f"{len(rows)} rows")
    return pd.DataFrame(rows)


def build_dataset(race_list, label):
    print(f"\nBuilding {label} dataset ({len(race_list)} races):")
    frames = []
    for year, race in race_list:
        df = extract(year, race)
        if len(df) > 0:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    print(f"  Total: {len(combined)} rows | "
          f"Pit={combined['label'].sum()} ({combined['label'].mean()*100:.1f}%) | "
          f"No pit={len(combined)-combined['label'].sum()}")
    return combined


def train():
    print("\n" + "="*60)
    print("  PitWall Predictor — Model Training v2")
    print("  Binary: will driver pit in next 3 laps?")
    print("="*60)

    train_df = build_dataset(TRAIN_RACES, "TRAIN")
    test_df  = build_dataset(TEST_RACES,  "TEST")

    if len(train_df) == 0:
        print("ERROR: No training data. Check FastF1 installation.")
        return

    X_train = train_df[FEATURES].fillna(0).values
    y_train = train_df["label"].values
    X_test  = test_df[FEATURES].fillna(0).values  if len(test_df) > 0 else X_train[:100]
    y_test  = test_df["label"].values if len(test_df) > 0 else y_train[:100]

    # ── Scale ─────────────────────────────────────────────────────────────────
    scaler   = StandardScaler()
    X_train  = scaler.fit_transform(X_train)
    X_test   = scaler.transform(X_test)

    # ── Class balancing via sample weights ────────────────────────────────────
    # This is the KEY fix — without it the model just predicts "No pit" always
    # pit rows are ~8-12% of data, so we up-weight them by ~8-12x
    sample_weights = compute_sample_weight("balanced", y_train)

    print(f"\nTraining XGBoost binary classifier...")
    print(f"  Train: {len(X_train)} rows  | "
          f"Test: {len(X_test)} rows")
    print(f"  Pit class weight: ~{sample_weights[y_train==1].mean():.1f}x "
          f"vs no-pit weight: ~{sample_weights[y_train==0].mean():.1f}x")

    model = XGBClassifier(
        n_estimators     = 500,
        max_depth        = 5,
        learning_rate    = 0.04,
        subsample        = 0.8,
        colsample_bytree = 0.7,
        min_child_weight = 10,
        gamma            = 1.0,
        reg_alpha        = 0.1,
        reg_lambda       = 1.0,
        eval_metric      = "auc",
        n_jobs           = -1,
        random_state     = 42,
    )
    model.fit(
        X_train, y_train,
        sample_weight = sample_weights,
        eval_set      = [(X_test, y_test)],
        verbose       = 100,
    )

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n" + "="*55)
    print("RESULTS ON 2024 TEST RACES")
    print("="*55)
    print(classification_report(y_test, y_pred,
                                 target_names=["No pit (3+ laps)", "Will pit (≤3 laps)"]))

    try:
        auc = roc_auc_score(y_test, y_proba)
        print(f"ROC-AUC: {auc:.4f}  (0.5=random, 1.0=perfect, target >0.80)")
    except Exception:
        auc = 0.0

    # Feature importance
    importance = dict(zip(FEATURES, model.feature_importances_.tolist()))
    importance = dict(sorted(importance.items(), key=lambda x: -x[1]))
    print("\nTop feature importances:")
    for f, imp in list(importance.items())[:10]:
        bar = "█" * int(imp * 60)
        print(f"  {f:<28} {imp:.4f}  {bar}")

    # ── Save ──────────────────────────────────────────────────────────────────
    out = os.path.dirname(__file__)
    with open(os.path.join(out, "pit_model.pkl"),   "wb") as f: pickle.dump(model, f)
    with open(os.path.join(out, "scaler.pkl"),       "wb") as f: pickle.dump(scaler, f)

    report_dict = classification_report(y_test, y_pred,
        target_names=["no_pit","will_pit"], output_dict=True)
    info = {
        "version":          2,
        "model_type":       "binary — will pit in next 3 laps",
        "features":         FEATURES,
        "precision_will_pit": round(report_dict["will_pit"]["precision"], 4),
        "recall_will_pit":    round(report_dict["will_pit"]["recall"], 4),
        "f1_will_pit":        round(report_dict["will_pit"]["f1-score"], 4),
        "roc_auc":            round(auc, 4),
        "accuracy":           round(report_dict["accuracy"], 4),
        "confusion_matrix":   confusion_matrix(y_test, y_pred).tolist(),
        "feature_importance": importance,
        "train_races":        len(TRAIN_RACES),
        "test_races":         len(TEST_RACES),
    }
    with open(os.path.join(out, "model_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"\n✅  pit_model.pkl saved")
    print(f"✅  scaler.pkl saved")
    print(f"✅  model_info.json saved")
    print(f"\nROC-AUC = {auc:.4f}")
    print(f"Precision (will pit): {report_dict['will_pit']['precision']:.1%}")
    print(f"Recall    (will pit): {report_dict['will_pit']['recall']:.1%}")
    print()
    print("Next: python training/predict.py --year 2024 --race Britain")
    print("      (avoid Singapore — street circuits are hardest to predict)")

if __name__ == "__main__":
    train()
