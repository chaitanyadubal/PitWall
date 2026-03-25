"""
PitWall Predictor — Test Script v2
====================================
Tests the trained binary model on a race.
Shows predictions lap-by-lap in the 5 laps before each actual pit stop.

Usage:
    python training/predict.py
    python training/predict.py --year 2024 --race Britain
    python training/predict.py --year 2024 --race Bahrain
    python training/predict.py --year 2024 --race Netherlands

BEST TEST RACES (clean tyre deg signals):
    Britain, Netherlands, Bahrain, Japan, Italy, Hungary
HARDEST (low deg, lots of SC):
    Monaco, Singapore, Azerbaijan, Las Vegas
"""

import os, sys, pickle, argparse, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

import fastf1

CACHE_DIR = os.path.join(os.path.dirname(__file__), "f1_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)

COMPOUND_MAP   = {"SOFT":3,"MEDIUM":2,"HARD":1,"INTERMEDIATE":4,"WET":5,"UNKNOWN":2}
COMPOUND_CLIFF = {"SOFT":22,"MEDIUM":35,"HARD":50,"INTERMEDIATE":15,"WET":10}

FEATURES = [
    "compound","tyre_age","lap_in_stint","laps_to_cliff","cliff_pct",
    "lap_delta_from_median","deg_rate_3","deg_rate_5","deg_rate_8",
    "s3_delta","track_temp","thermal_stress","sc_active",
    "race_pct","laps_remaining","recent_fastest_lap",
]


def load_model():
    base = os.path.dirname(__file__)
    mp   = os.path.join(base, "pit_model.pkl")
    sp   = os.path.join(base, "scaler.pkl")
    if not os.path.exists(mp):
        print("ERROR: pit_model.pkl not found. Run train_model.py first.")
        sys.exit(1)
    with open(mp,"rb") as f: model  = pickle.load(f)
    with open(sp,"rb") as f: scaler = pickle.load(f)
    return model, scaler


def feats_for_lap(drv, ln, total_laps, stint_starts, stint_medians,
                  clean, track_temp_map, sc_laps):
    row = drv[drv["LapNumber"] == ln]
    if not len(row): return None
    row = row.iloc[0]
    if pd.notna(row.get("PitInTime")): return None

    compound_raw = str(row.get("Compound","UNKNOWN")).upper()
    compound_enc = COMPOUND_MAP.get(compound_raw, 2)
    cliff        = COMPOUND_CLIFF.get(compound_raw, 35)
    tyre_age     = float(row.get("TyreLife",0) or 0)
    ss           = max((s for s in stint_starts if s <= ln), default=1)
    lap_in_stint = max(0, ln - ss)
    laps_to_cliff= max(0, cliff - tyre_age)
    cliff_pct    = min(1.0, tyre_age/cliff) if cliff>0 else 0

    if pd.isna(row.get("LapTime")): return None
    lt_s = row["LapTime"].total_seconds()
    if lt_s <= 0 or lt_s > 200: return None

    median_pace  = stint_medians.get(ss, float(clean["LapTime"].dt.total_seconds().median()))
    lap_delta    = lt_s - median_pace

    stint_clean  = drv[(drv["LapNumber"]>=ss)&(drv["LapNumber"]<=ln)
                       &drv["PitInTime"].isna()&drv["PitOutTime"].isna()
                       &drv["LapTime"].notna()]

    def slope(n):
        sl = stint_clean.tail(n)
        if len(sl)<2: return 0.0
        t  = sl["LapTime"].dt.total_seconds().values
        xs = np.arange(len(t))
        xm,ym = xs.mean(),t.mean()
        den = ((xs-xm)**2).sum() or 1
        return float(((xs-xm)*(t-ym)).sum()/den)

    s3_delta = 0.0
    if pd.notna(row.get("Sector3Time")):
        s3 = row["Sector3Time"].total_seconds()
        all_s3 = clean["Sector3Time"].dt.total_seconds().dropna()
        if len(all_s3)>=3:
            s3_delta = s3 - float(all_s3.quantile(0.10))

    track_temp    = track_temp_map.get(ln, 35.0)
    thermal_stress= (track_temp/40.0)*cliff_pct*compound_enc
    race_pct      = ln/total_laps if total_laps>0 else 0
    laps_rem      = total_laps - ln
    recent_clean  = clean[clean["LapNumber"]<=ln].tail(5)
    recent_best   = float(recent_clean["LapTime"].dt.total_seconds().min()) if len(recent_clean)>0 else lt_s
    recent_fastest= lt_s - recent_best

    return [
        compound_enc, tyre_age, lap_in_stint, laps_to_cliff, cliff_pct,
        lap_delta, slope(3), slope(5), slope(8),
        s3_delta, track_temp, thermal_stress, 1 if ln in sc_laps else 0,
        race_pct, laps_rem, recent_fastest
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--race", type=str, default="Britain")
    args = parser.parse_args()

    model, scaler = load_model()

    print(f"\nLoading {args.year} {args.race} Race...")
    session = fastf1.get_session(args.year, args.race, "R")
    session.load(telemetry=False, weather=True, messages=True)
    laps    = session.laps.copy()
    weather = session.weather_data.copy() if session.weather_data is not None else pd.DataFrame()
    total_laps = int(laps["LapNumber"].max())
    print(f"  {total_laps} laps, {laps['DriverNumber'].nunique()} drivers")

    # Track temp
    track_temp_map = {}
    if len(weather)>0 and "Time" in weather.columns:
        weather = weather.sort_values("Time")
        for ln in range(1, total_laps+1):
            lst = laps[laps["LapNumber"]==ln]["LapStartTime"].dropna()
            if len(lst)>0:
                idx = (weather["Time"]-lst.iloc[0]).abs().idxmin()
                track_temp_map[ln] = float(weather.loc[idx,"TrackTemp"])

    # SC laps
    sc_laps = set()
    try:
        msgs = session.race_control_messages
        col  = "Message" if "Message" in msgs.columns else "Msg"
        for _,m in msgs[msgs[col].str.contains("SAFETY CAR|VIRTUAL SAFETY",na=False,case=False)].iterrows():
            sl = int(m.get("Lap",0) or 0)
            [sc_laps.add(sl+o) for o in range(-1,5) if sl>0]
    except Exception:
        pass

    print(f"\n{'='*88}")
    print(f"PIT STOP PREDICTIONS — {args.year} {args.race.upper()}")
    print(f"{'='*88}")
    print(f"{'Driver':<6} {'Lap':>4} {'Cmpd':>5} {'Age':>4} {'Delta':>7} "
          f"{'Deg3':>7} {'TrackT':>7} {'PitProb':>8} {'Signal':>22} {'Correct?'}")
    print("-"*88)

    correct = total = 0
    tp = fp = tn = fn = 0

    for driver in sorted(laps["DriverNumber"].unique()):
        drv = laps[laps["DriverNumber"]==driver].sort_values("LapNumber").copy()
        abbr = drv["Driver"].iloc[0] if "Driver" in drv.columns else str(driver)

        clean = drv[drv["PitInTime"].isna()&drv["PitOutTime"].isna()&drv["LapTime"].notna()]
        if len(clean) < 8: continue

        # Stint starts
        stint_starts = [1]
        for _,r in drv.iterrows():
            if pd.notna(r.get("PitInTime")):
                nl = int(r["LapNumber"])+1
                if nl<=total_laps: stint_starts.append(nl)

        # Stint medians
        stint_medians = {}
        for ss in stint_starts:
            sl = drv[(drv["LapNumber"]>=ss+4)&(drv["LapNumber"]<=ss+14)
                     &drv["PitInTime"].isna()&drv["PitOutTime"].isna()
                     &drv["LapTime"].notna()]
            if len(sl)>=3:
                stint_medians[ss] = float(sl["LapTime"].dt.total_seconds().median())
            elif len(sl)>0:
                stint_medians[ss] = float(sl["LapTime"].dt.total_seconds().mean())
            else:
                stint_medians[ss] = float(clean["LapTime"].dt.total_seconds().median())

        # Actual pit laps
        pit_laps = sorted(int(r["LapNumber"]) for _,r in drv.iterrows() if pd.notna(r.get("PitInTime")))

        shown = set()
        for pit_lap in pit_laps:
            for look_back in range(5, 0, -1):
                check_lap = pit_lap - look_back
                if check_lap < 1 or check_lap in shown: continue
                shown.add(check_lap)

                f = feats_for_lap(drv, check_lap, total_laps,
                                  stint_starts, stint_medians, clean,
                                  track_temp_map, sc_laps)
                if f is None: continue

                X  = scaler.transform([f])
                prob = float(model.predict_proba(X)[0][1])

                # Urgency thresholds
                if prob >= 0.60:   signal = "🔴 PIT VERY LIKELY"
                elif prob >= 0.40: signal = "🟠 PIT LIKELY"
                elif prob >= 0.25: signal = "🟡 MONITOR"
                else:              signal = "⬜ No pit soon"

                # Actual label
                actual = 0
                for ahead in range(1,4):
                    future = drv[drv["LapNumber"]==check_lap+ahead]
                    if len(future)>0 and pd.notna(future.iloc[0].get("PitInTime")):
                        actual = 1; break

                pred = 1 if prob >= 0.35 else 0
                if pred==1 and actual==1: tp+=1; correct+=1
                elif pred==0 and actual==0: tn+=1; correct+=1
                elif pred==1 and actual==0: fp+=1
                else: fn+=1
                total += 1

                check_row = drv[drv["LapNumber"]==check_lap]
                if not len(check_row): continue
                check_row = check_row.iloc[0]
                cmpd = str(check_row.get("Compound","?")).upper()[:3]
                age  = int(check_row.get("TyreLife",0) or 0)
                lt   = check_row.get("LapTime")
                median_p = stint_medians.get(max(s for s in stint_starts if s <= check_lap), 0)
                delta = (lt.total_seconds()-median_p) if pd.notna(lt) else 0

                flag = "✓" if pred==actual else "✗"
                print(f"{abbr:<6} {check_lap:>4} {cmpd:>5} {age:>4} "
                      f"{delta:>+7.3f} {f[6]:>+7.4f} "
                      f"{track_temp_map.get(check_lap,35):>6.1f}°C "
                      f"{prob:>7.1%}  {signal:<22} {flag}")

    if total > 0:
        print(f"\n{'='*88}")
        precision = tp/(tp+fp) if (tp+fp)>0 else 0
        recall    = tp/(tp+fn) if (tp+fn)>0 else 0
        f1        = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0
        print(f"Overall accuracy : {correct}/{total} = {correct/total:.1%}")
        print(f"Precision (pit)  : {precision:.1%}  — of predicted pits, how many were real")
        print(f"Recall    (pit)  : {recall:.1%}  — of real pits, how many we caught")
        print(f"F1 score         : {f1:.1%}")
        print(f"Confusion: TP={tp} TN={tn} FP={fp} FN={fn}")
        print()
        if recall < 0.50:
            print("Tip: Recall is low — model is missing pits. Try lower threshold (0.25 instead of 0.35)")
        if precision < 0.50:
            print("Tip: Precision is low — model has false alarms. Feature engineering needs work.")
        if f1 > 0.60:
            print("✅ Good result! F1 > 0.60 on a real F1 race is strong.")


if __name__ == "__main__":
    main()
