"""Offline cohort analyses. ADADIP_DATA is the extract folder; ADADIP_OUT receives aggregate CSV files."""
import io
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(os.environ["ADADIP_DATA"])
OUT_DIR = Path(os.environ["ADADIP_OUT"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

def riv_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 100.0 * (1.0 - ss_res / ss_tot)

def ridge_fit_predict(X_tr, y_tr, X_te, alpha=50.0):
    X1_tr = np.column_stack([np.ones(len(X_tr)), X_tr])
    X1_te = np.column_stack([np.ones(len(X_te)), X_te])
    reg = np.eye(X1_tr.shape[1]) * alpha
    reg[0, 0] = 0.0
    w = np.linalg.solve(X1_tr.T @ X1_tr + reg, X1_tr.T @ y_tr)
    return X1_tr @ w, X1_te @ w, w[1:]

def kfold_indices(n, k=10, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    return [(np.concatenate([folds[j] for j in range(k) if j != i]), folds[i]) for i in range(k)]

def group_kfold_indices(groups, k=10, seed=42):
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    g_folds = np.array_split(uniq, k)
    splits = []
    for i in range(k):
        te_mask = np.isin(groups, list(g_folds[i]))
        splits.append((np.where(~te_mask)[0], np.where(te_mask)[0]))
    return splits

# ==============================================================================
# COHORT 2: UCI Diabetes 130-US Hospitals (101,766 Inpatient Encounters)
# ==============================================================================
def run_cohort2_uci130(patient=False, known=False):
    print("\n================ COHORT 2: UCI Diabetes 130-US Hospitals ================", flush=True)
    zip_path = DATA / "cohort2_us_uci_130_hospitals.zip"
    with zipfile.ZipFile(zip_path, "r") as zf:
        df = pd.read_csv(io.BytesIO(zf.read("diabetic_data.csv")), low_memory=False)

    df = df.replace("?", np.nan)
    df["los"] = pd.to_numeric(df["time_in_hospital"], errors="coerce")
    df = df.dropna(subset=["los", "diag_1"]).reset_index(drop=True).copy()
    if known:
        df = df.dropna(subset=["medical_specialty"]).reset_index(drop=True)
    df["log_los"] = np.log1p(df["los"])

    # Clean ICD-9 3-char principal diagnosis + procedure tier (DIP paradigm: Dx + Proc)
    df["dx3"] = df["diag_1"].astype(str).str.split(".").str[0].str.strip()
    df["dx_chap"] = df["dx3"].str[0]
    df["num_proc"] = pd.to_numeric(df["num_procedures"], errors="coerce").fillna(0).astype(int)
    df["proc_tier"] = np.where(df["num_proc"] == 0, "P0", np.where(df["num_proc"] <= 2, "P1_2", "P3_PLUS"))
    df["n_diag"] = pd.to_numeric(df["number_diagnoses"], errors="coerce").fillna(1).astype(int)
    df["is_multimorbid"] = (df["n_diag"] >= 8).astype(int)
    df["is_elderly"] = df["age"].isin(["[70-80)", "[80-90)", "[90-100)"]).astype(int)
    df["is_emerg"] = (pd.to_numeric(df["admission_type_id"], errors="coerce") == 1).astype(int)
    df["is_high_med"] = (pd.to_numeric(df["num_medications"], errors="coerce").fillna(0) >= 16).astype(int)
    df["is_high_lab"] = (pd.to_numeric(df["num_lab_procedures"], errors="coerce").fillna(0) >= 45).astype(int)
    df["is_readmit30"] = (df["readmitted"] == "<30").astype(int)
    df["is_medicaid_sp"] = df["payer_code"].isin(["MD", "SP"]).astype(int)  # Medicaid or Self-Pay
    df["spec"] = df["medical_specialty"].fillna("General").astype(str)

    print(f"Cleaned Cohort 2: N={len(df):,} encounters | Unique ICD-9 dx3={df['dx3'].nunique()} | Median LOS={df['los'].median():.1f}d | 30d Readmit={df['is_readmit30'].mean()*100:.2f}%", flush=True)

    y_log = df["log_los"].values
    def train_rules(tr):
        # Static DIP: dx3 | proc_tier (min_n=15)
        raw = df["dx3"] + "|" + df["proc_tier"]
        vc = raw.iloc[tr].value_counts()
        valid = set(vc[vc >= 15].index)
        g_static = pd.Series(np.where(raw.isin(valid), raw, "COMP|" + df["dx_chap"]), index=df.index)

        # Module 2: Constrained merge + Auditable Split
        m1 = df["dx3"] + "|ANY"
        vc1 = m1.iloc[tr].value_counts()
        valid1 = set(vc1[vc1 >= 15].index)
        g_m2 = pd.Series(np.where(raw.isin(valid), raw, np.where(m1.isin(valid1), "M1|" + m1, "M2|" + df["dx_chap"])), index=df.index)
        n_sparse_cells = int(raw[~raw.isin(valid)].nunique())
        n_sparse_stays = int((~raw.isin(valid)).sum())

        axes = ["is_high_med", "is_high_lab", "is_multimorbid", "is_elderly", "is_emerg"]
        y_log = df["log_los"].values
        new_g = g_m2.values.copy()
        n_splits = 0
        for g_name, idxs in g_m2.iloc[tr].groupby(g_m2.iloc[tr]).groups.items():
            if len(idxs) < 120:
                continue
            yg = y_log[idxs]
            tv = np.var(yg)
            if tv < 1e-6:
                continue
            best_ax, best_gain = None, 0.0
            for ax in axes:
                v = df[ax].values[idxs]
                n1, n0 = v.sum(), len(v) - v.sum()
                if n1 < 30 or n0 < 30:
                    continue
                wv = (n1 * np.var(yg[v == 1]) + n0 * np.var(yg[v == 0])) / len(yg)
                gain = 1.0 - wv / tv
                if gain > best_gain:
                    best_gain, best_ax = gain, ax
            if best_ax is not None and best_gain >= 0.04:
                idxs = np.flatnonzero(g_m2.values == g_name)
                v = df[best_ax].values[idxs]
                new_g[idxs] = np.where(v == 1, f"{g_name}|S:{best_ax}=1", f"{g_name}|S:{best_ax}=0")
                n_splits += 1
        g_m2 = pd.Series(new_g, index=df.index)

        return g_static, g_m2

    cov_cols = ["is_high_med", "is_high_lab", "is_multimorbid", "is_elderly", "is_emerg", "num_proc"]
    X_cov = df[cov_cols].values.astype(float)
    y_raw = df["los"].values
    design = "patient_nbr" if patient else "spec"
    if df[design].isna().any():
        raise ValueError("Missing validation key")
    g_splits = group_kfold_indices(df[design].values)
    for tr, te in g_splits:
        assert not set(df[design].iloc[tr]).intersection(df[design].iloc[te])
    rows = []
    # Predict each record exactly once with its held-out group.
    predictions = np.full((len(df), 3), np.nan)
    for tr, te in g_splits:
        static, adaptive = train_rules(tr)
        for column, (grp, use_ridge) in enumerate([(static,False), (adaptive,False), (adaptive,True)]):
            g_tr, g_te = grp.values[tr], grp.values[te]
            gm = pd.DataFrame({"g": g_tr, "y": y_log[tr]}).groupby("g")["y"].mean()
            gmean = y_log[tr].mean()
            b_tr = pd.Series(g_tr).map(gm).fillna(gmean).values
            b_te = pd.Series(g_te).map(gm).fillna(gmean).values
            if use_ridge:
                a_tr, a_te, _ = ridge_fit_predict(X_cov[tr], y_log[tr] - b_tr, X_cov[te], alpha=50.0)
                plog = b_te + a_te
                sm = np.mean(np.exp(y_log[tr] - (b_tr + a_tr)))
            else:
                plog = b_te
                sm = np.mean(np.exp(y_log[tr] - b_tr))
            predictions[te, column] = np.exp(plog) * sm - 1
    assert np.isfinite(predictions).all()
    for name,p_lso in zip(["Static", "Adaptive", "AdaDIP"],predictions.T):
        ho = (y_raw > 2.0 * np.maximum(p_lso, 1.0)).astype(float)
        r_readm = ho[df["is_readmit30"].values == 1].mean()
        r_non = ho[df["is_readmit30"].values == 0].mean()
        rows.append({
            "Subset": "Known specialty" if known else "All",
            "Holdout": design,
            "Encounters": len(df),
            "Patients": df.patient_nbr.nunique(),
            "Model": name,
            "RIV_pct": round(riv_score(y_raw,p_lso), 2),
            "MAE_days": round(np.mean(np.abs(y_raw-p_lso)), 2),
            "Readmit30_HO_Ratio": round(r_readm / r_non, 3),
        })
    res_df = pd.DataFrame(rows)
    print(res_df.to_string(index=False))
    return res_df

def run_cohort3_cms_national():
    print("\n================ COHORT 3: US CMS Medicare IPPS (15 States) ================", flush=True)
    df = pd.read_csv(DATA / "cohort3_us_cms_national_25k.csv.gz", low_memory=False)
    print("CMS columns:", list(df.columns))
    # Map standard CMS Inpatient PUF columns
    df["pay"] = pd.to_numeric(df["Avg_Tot_Pymt_Amt"], errors="coerce")
    df["discharges"] = pd.to_numeric(df["Tot_Dschrgs"], errors="coerce")
    df["drg"] = df["DRG_Cd"].astype(str).str.strip()
    df["drg_desc"] = df["DRG_Desc"].fillna("").astype(str)
    df["state"] = df["Rndrng_Prvdr_State_Abrvtn"].astype(str).str.strip()
    df["prov"] = df["Rndrng_Prvdr_CCN"].astype(str).str.strip()
    df["ruca"] = pd.to_numeric(df["Rndrng_Prvdr_RUCA"], errors="coerce").fillna(1.0)
    df = df.dropna(subset=["pay", "discharges", "drg", "state"]).copy()
    df = df[(df["pay"] >= 1000) & (df["pay"] <= 250000)].reset_index(drop=True).copy()
    df["log_pay"] = np.log1p(df["pay"])

    # Structural covariates: Rural/Non-Metro (RUCA >= 4), MCC/CC severity in DRG_Desc, High-volume provider
    df["is_rural"] = (df["ruca"] >= 4.0).astype(int)
    df["has_mcc"] = df["drg_desc"].str.contains("WITH MCC", case=False, na=False).astype(int)
    df["has_cc"] = df["drg_desc"].str.contains("WITH CC", case=False, na=False).astype(int)
    df["log_vol"] = np.log1p(df["discharges"])

    # Base DRG family (strip MCC/CC suffix to simulate base clinical grouping before adaptive split)
    df["drg_base"] = df["drg_desc"].str.replace(r"\s+WITH\s+MCC.*|\s+WITH\s+CC.*|\s+WITHOUT\s+CC/MCC.*", "", regex=True).str.strip()

    n_states = df["state"].nunique()
    n_provs = df["prov"].nunique()
    n_rural = df.loc[df["is_rural"] == 1, "prov"].nunique()
    print(f"Cleaned Cohort 3: N={len(df):,} provider-DRG cells ({int(df['discharges'].sum()):,} Medicare discharges) across {n_states} US states/territories & {n_provs} hospitals ({n_rural} rural/micropolitan).", flush=True)

    # Evaluate Leave-State-Out (state groups) & 10-fold CV
    # 1. Static Base DRG (unadjusted) vs 2. AdaDIP (Base DRG + Auditable MCC/CC Split + L2 Ridge Rural/Volume Calibration) vs 3. Official Full MS-DRG
    y_raw = df["pay"].values
    y_log = df["log_pay"].values
    cov_cols = ["has_mcc", "has_cc", "is_rural", "log_vol"]
    X_cov = df[cov_cols].values.astype(float)

    g_base = df["drg_base"]
    g_msdrg = df["drg"]
    # Module 2 split on base DRG using MCC/CC
    g_m2 = df["drg_base"] + np.where(df["has_mcc"] == 1, "|MCC", np.where(df["has_cc"] == 1, "|CC", "|NONE"))

    sp_cv = kfold_indices(len(df), k=10, seed=42)
    sp_lso = group_kfold_indices(df["state"].values, k=10, seed=42)  # Leave-State-Out!

    rows = []
    for name, grp, use_ridge in [
        ("1. Static Base DRG (No Severity/Geo)", g_base, False),
        ("2. Official CMS MS-DRG (No Geo Ridge)", g_msdrg, False),
        ("3. AdaDIP (M2 Split + L2 Ridge Calib)", g_m2, True),
    ]:
        def run_s(sp):
            preds = np.zeros(len(df))
            for tr, te in sp:
                g_tr, g_te = grp.values[tr], grp.values[te]
                gm = pd.DataFrame({"g": g_tr, "y": y_log[tr]}).groupby("g")["y"].mean()
                gmean = y_log[tr].mean()
                b_tr = pd.Series(g_tr).map(gm).fillna(gmean).values
                b_te = pd.Series(g_te).map(gm).fillna(gmean).values
                if use_ridge:
                    a_tr, a_te, _ = ridge_fit_predict(X_cov[tr], y_log[tr] - b_tr, X_cov[te], alpha=50.0)
                    plog = b_te + a_te
                    sm = np.mean(np.exp(y_log[tr] - (b_tr + a_tr)))
                else:
                    plog = b_te
                    sm = np.mean(np.exp(y_log[tr] - b_tr))
                preds[te] = np.exp(plog) * sm - 1
            return preds

        p_cv = run_s(sp_cv)
        p_lso = run_s(sp_lso)
        # Rural vs Urban High-Deviation (>1.5x predicted) ratio
        ho = (y_raw > 1.5 * np.maximum(p_lso, 1.0)).astype(float)
        r_rur = ho[df["is_rural"].values == 1].mean()
        r_urb = ho[df["is_rural"].values == 0].mean()
        rows.append({
            "Cohort": "US CMS (15 States)",
            "Architecture": name,
            "N_Groups": int(grp.nunique()),
            "CV_RIV": round(riv_score(y_raw, p_cv), 2),
            "LeaveStateOut_RIV": round(riv_score(y_raw, p_lso), 2),
            "LSO_MAE_USD": round(np.mean(np.abs(y_raw - p_lso)), 2),
            "Rural_Urban_HO_Ratio": round(r_rur / r_urb, 3) if r_urb > 0 else np.nan,
        })
    res_df = pd.DataFrame(rows)
    print(res_df.to_string(index=False))
    res_df.to_csv(os.path.join(OUT_DIR, "cohort3_cms_national_adadip_results.csv"), index=False)
    return res_df


def compute_riv(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 100.0 * (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def standardized_ridge_predict(X_tr, y_tr_log, X_te, lam=10.0):
    # Standardize features on train only
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    # Add intercept (unpenalized)
    n_tr, p = Z_tr.shape
    A_tr = np.column_stack([np.ones(n_tr), Z_tr])
    A_te = np.column_stack([np.ones(len(Z_te)), Z_te])
    pen = np.eye(p + 1) * lam
    pen[0, 0] = 0.0
    beta = np.linalg.solve(A_tr.T @ A_tr + pen, A_tr.T @ y_tr_log)
    pred_log = A_te @ beta
    # Duan smearing correction on train residuals
    resid = y_tr_log - (A_tr @ beta)
    smear = np.mean(np.exp(np.clip(resid, -3.0, 3.0)))
    return pred_log, smear, beta, mu, sd


# ==============================================================================
# COHORT 4: EUROPE — EUROSTAT INPATIENT ALOS BY ICD-10 (hlth_co_inpst, 2019-2021)
# ==============================================================================
def run_europe_eurostat():
    t0 = time.time()
    path = DATA / "cohort4_europe_eurostat_hlth_co_inpst.csv.gz"
    df = pd.read_csv(path, low_memory=False)
    print(f"[Europe Eurostat] Raw rows: {len(df):,}")
    print("  indic_he:", df["indic_he"].unique()[:5])
    print("  sex:", df["sex"].unique()[:5])
    print("  age unique count:", df["age"].nunique(), df["age"].unique()[:10])
    print("  geo count:", df["geo"].nunique(), sorted(df["geo"].dropna().unique())[:15])
    print("  years:", sorted(df["TIME_PERIOD"].dropna().unique()))

    # Filter to valid ALOS rows, specific age bands, M/F sex, sovereign countries (2-letter geo),
    # and specific ICD-10/ISHMT diagnoses (exclude aggregate totals)
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    df["TIME_PERIOD"] = pd.to_numeric(df["TIME_PERIOD"], errors="coerce")
    agg_icd = {"A-T_Z", "TOTAL", "A00-B99", "C00-D48", "D50-D89", "E00-E90", "F00-F99",
               "G00-G99", "H00-H59", "H60-H95", "I00-I99", "J00-J99", "K00-K93", "L00-L99",
               "M00-M99", "N00-N99", "O00-O99", "P00-P96", "Q00-Q99", "R00-R99", "S00-T98",
               "V01-Y98", "Z00-Z99"}
    sub = df[
        (df["indic_he"] == "ALOS") &
        (df["sex"].isin(["M", "F"])) &
        (~df["age"].isin(["TOTAL","UNK"])) &
        (df["geo"].str.len() == 2) &
        (~df["icd10"].isin(agg_icd)) &
        (df["OBS_VALUE"].notna()) &
        (df["OBS_VALUE"] >= 0.5) &
        (df["OBS_VALUE"] <= 120.0)
    ].copy()

    # Keep countries with substantial reporting (>= 500 diagnosis-age-sex cells)
    geo_counts = sub["geo"].value_counts()
    valid_geos = geo_counts[geo_counts >= 500].index
    sub = sub[sub["geo"].isin(valid_geos)].copy().reset_index(drop=True)

    # Parse age band numeric midpoint
    def parse_age_mid(a):
        a = str(a)
        if a == "Y_LT1":
            return 0.5
        if a == "Y1-4":
            return 2.5
        if a.startswith("Y_GE"):
            return float(a.replace("Y_GE", "")) + 2.5
        if a.startswith("Y") and "-" in a:
            parts = a[1:].split("-")
            return 0.5 * (float(parts[0]) + float(parts[1]))
        return 45.0

    sub["age_mid"] = sub["age"].apply(parse_age_mid)
    sub["is_elderly"] = (sub["age_mid"] >= 65.0).astype(float)
    sub["is_very_old"] = (sub["age_mid"] >= 80.0).astype(float)
    sub["is_pediatric"] = (sub["age_mid"] < 15.0).astype(float)
    sub["is_female"] = (sub["sex"] == "F").astype(float)
    sub["age_norm"] = sub["age_mid"] / 100.0
    sub["age_sq"] = sub["age_norm"] ** 2
    sub["year_norm"] = (sub["TIME_PERIOD"] - 2019.0) / 4.0

    n_rows = len(sub)
    n_countries = sub["geo"].nunique()
    n_icd = sub["icd10"].nunique()
    years = sorted(sub["TIME_PERIOD"].unique().tolist())
    med_alos = sub["OBS_VALUE"].median()
    print(f"[Europe Eurostat] Cleaned cells: {n_rows:,} | Countries: {n_countries} | ICD-10/ISHMT groups: {n_icd} | Years: {years} | Median ALOS: {med_alos:.2f} d")

    # Feature matrix for M3 (purely demographic & temporal — no country indicator)
    feat_cols = ["age_norm", "age_sq", "is_elderly", "is_very_old", "is_pediatric", "is_female", "year_norm"]
    X_all = sub[feat_cols].values.astype(float)
    y = sub["OBS_VALUE"].values.astype(float)
    y_log = np.log(y)

    # Define M2 auditable splitting rule (fit on train fold only)
    def fit_predict_fold(tr_idx, te_idx):
        tr = sub.iloc[tr_idx]
        te = sub.iloc[te_idx]
        global_mean = tr["OBS_VALUE"].mean()
        global_log_mean = np.log(tr["OBS_VALUE"]).mean()

        # 1) Static ISHMT/ICD-10 Baseline
        grp_mean = tr.groupby("icd10")["OBS_VALUE"].mean()
        pred_static = te["icd10"].map(grp_mean).fillna(global_mean).values

        # 2) +M2 Auditable Age-Band Splitting (pediatric / adult / elderly / very-old)
        # Age strata with shrinkage toward training diagnosis means
        tr_age_tier = np.where(tr["is_pediatric"] > 0, "PED",
                      np.where(tr["is_very_old"] > 0, "OLD80",
                      np.where(tr["is_elderly"] > 0, "ELD65", "ADULT")))
        te_age_tier = np.where(te["is_pediatric"] > 0, "PED",
                      np.where(te["is_very_old"] > 0, "OLD80",
                      np.where(te["is_elderly"] > 0, "ELD65", "ADULT")))
        tr_tmp = pd.DataFrame({"icd10": tr["icd10"].values, "tier": tr_age_tier, "y": tr["OBS_VALUE"].values})
        te_tmp = pd.DataFrame({"icd10": te["icd10"].values, "tier": te_age_tier})

        tr_tmp["subgrp"] = tr_tmp["icd10"] + "__" + tr_tmp["tier"]
        te_tmp["subgrp"] = te_tmp["icd10"] + "__" + te_tmp["tier"]

        # Empirical Bayes shrinkage for sparse sub-cells (k=10)
        parent_mean = tr_tmp.groupby("icd10")["y"].mean()
        sub_stats = tr_tmp.groupby(["icd10", "subgrp"])["y"].agg(["count", "mean"]).reset_index()
        sub_stats["p_mean"] = sub_stats["icd10"].map(parent_mean)
        sub_stats["eb_mean"] = (sub_stats["count"] * sub_stats["mean"] + 10.0 * sub_stats["p_mean"]) / (sub_stats["count"] + 10.0)
        sub_map = dict(zip(sub_stats["subgrp"], sub_stats["eb_mean"]))
        pred_m2 = te_tmp["subgrp"].map(sub_map).fillna(te_tmp["icd10"].map(parent_mean)).fillna(global_mean).values

        # 3) AdaDIP Full (+M2 + M3 L2 Ridge on log residuals)
        tr_base_log = np.log(np.clip(tr_tmp["subgrp"].map(sub_map).fillna(tr_tmp["icd10"].map(parent_mean)).fillna(global_mean).values, 0.5, None))
        te_base_log = np.log(np.clip(pred_m2, 0.5, None))
        resid_tr = np.log(tr["OBS_VALUE"].values) - tr_base_log
        pred_resid_log, smear, beta, _, _ = standardized_ridge_predict(X_all[tr_idx], resid_tr, X_all[te_idx], lam=20.0)
        pred_full = np.exp(te_base_log + pred_resid_log) * smear

        return pred_static, pred_m2, pred_full, len(sub_map)

    rows=[]
    a,b,c=[np.zeros(len(y)) for _ in range(3)]
    def record(name,t):
        rows.append([name,len(y[t])]+[riv_score(y[t],x[t]) for x in (a,b,c)]+[np.mean(abs(y[t]-x[t])) for x in (a,b,c)])
    for country in sorted(sub.geo.unique()):
        t=sub.geo.values==country
        a[t],b[t],c[t],_=fit_predict_fold(np.where(~t)[0],np.where(t)[0])
        record(country,t)
    record('All',slice(None))
    pd.DataFrame(rows,columns='Country Cells StaticRIV GroupRIV FullRIV StaticMAE GroupMAE FullMAE'.split()).to_csv(OUT_DIR/'Europe26.csv',index=False)
run_europe_eurostat()
