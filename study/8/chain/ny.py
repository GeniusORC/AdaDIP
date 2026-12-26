"""New York discharge analyses. Outputs contain aggregate estimates only."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

def clean_sparcs(df, cap=None):
    df = df.copy()
    df["los"] = pd.to_numeric(df["length_of_stay"].astype(str).str.replace("+", "", regex=False).str.strip(), errors="coerce")
    df["cost"] = pd.to_numeric(df["total_costs"].astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")
    df = df.dropna(subset=["los", "cost", "permanent_facility_id", "ccsr_diagnosis_code"]).copy()
    df = df[(df["los"] >= 1) & (df["los"] <= 120) & (df["cost"] >= 500) & (df["cost"] <= 500000)].copy()

    c_hi = df["cost"].quantile(0.995) if cap is None else cap
    df.attrs["cap"] = c_hi
    df = df[df["cost"] <= c_hi].copy()

    df["hosp_id"] = df["permanent_facility_id"].astype(str).str.strip()
    df["dx"] = df["ccsr_diagnosis_code"].astype(str).str.strip()
    df["dx_cat"] = df["dx"].str[:3]
    df["proc"] = df["ccsr_procedure_code"].fillna("NO_PROC").astype(str).str.strip()
    df.loc[df["proc"].isin(["", "nan", "None"]), "proc"] = "NO_PROC"
    df["proc_cat"] = np.where(df["proc"] == "NO_PROC", "NO_PROC", df["proc"].str[:3])
    df["dx_desc"] = df["ccsr_diagnosis_description"].fillna("").astype(str).str.strip()
    df["proc_desc"] = df["ccsr_procedure_description"].fillna("").astype(str).str.strip()
    df["sev"] = pd.to_numeric(df["apr_severity_of_illness_code"], errors="coerce").fillna(2).astype(int)
    df["is_severe"] = (df["sev"] >= 3).astype(int)
    df["is_elderly"] = (df["age_group"].astype(str).str.contains("70", na=False)).astype(int)
    df["is_emerg"] = (df["type_of_admission"].astype(str).str.lower() == "emergency").astype(int)
    df["is_ed"] = (df["emergency_department_indicator"].astype(str).str.upper() == "Y").astype(int)
    df["is_surg"] = (df["apr_medical_surgical"].astype(str).str.lower() == "surgical").astype(int)
    df["is_medicaid"] = (df["payment_typology_1"].astype(str).str.contains("Medicaid", case=False, na=False)).astype(int)
    df["year"] = pd.to_numeric(df["discharge_year"], errors="coerce").fillna(2021).astype(int)
    df["log_cost"] = np.log1p(df["cost"])
    df["log_los"] = np.log1p(df["los"])

    # Estimate the cutoff from sites with >=50 cases. Apply it to all sites.
    h_stats = df.groupby("hosp_id").agg(n=("is_medicaid", "size"), med_share=("is_medicaid", "mean"))
    thresh = h_stats.loc[h_stats["n"] >= 50, "med_share"].quantile(0.75)
    sn_hosps = set(h_stats[h_stats["med_share"] >= thresh].index)
    df["is_safetynet"] = df["hosp_id"].isin(sn_hosps).astype(int)
    return df.reset_index(drop=True)

def ridge_fit_predict(X_tr, y_tr, X_te, alpha=50.0):
    # Closed-form L2 Ridge with unpenalized intercept
    X1_tr = np.column_stack([np.ones(len(X_tr)), X_tr])
    X1_te = np.column_stack([np.ones(len(X_te)), X_te])
    reg = np.eye(X1_tr.shape[1]) * alpha
    reg[0, 0] = 0.0
    w = np.linalg.solve(X1_tr.T @ X1_tr + reg, X1_tr.T @ y_tr)
    return X1_tr @ w, X1_te @ w, w[1:]

def build_groups_m2_merge_split(df, target_col="log_cost", min_n=15, split_min_n=120, min_delta_r2=0.04, sn=True):
    raw = df["dx"] + "|" + df["proc"]
    vc = raw.value_counts()
    valid = set(vc[vc >= min_n].index)
    m1 = df["dx"] + "|" + df["proc_cat"]
    vc1 = m1.value_counts()
    valid1 = set(vc1[vc1 >= min_n].index)
    m2 = df["dx"] + "|ANY"
    vc2 = m2.value_counts()
    valid2 = set(vc2[vc2 >= min_n].index)

    grp = np.where(raw.isin(valid), raw,
          np.where(m1.isin(valid1), "M1|" + m1,
          np.where(m2.isin(valid2), "M2|" + m2, "M3|" + df["dx_cat"])))
    grp = pd.Series(grp, index=df.index)
    n_merged_cells = int((~raw.isin(valid)).sum())
    n_unique_sparse = int(raw[~raw.isin(valid)].nunique())

    axes = ["is_severe", "is_surg", "is_elderly", "is_emerg", "is_safetynet"]
    if not sn: axes=axes[:-1]
    y = df[target_col].values
    new_grp = grp.to_numpy(dtype=object,copy=True)
    splits_made = []

    for g_name, idxs in grp.groupby(grp).groups.items():
        if len(idxs) < split_min_n:
            continue
        yg = y[idxs]
        tot_var = np.var(yg)
        if tot_var < 1e-6:
            continue
        best_ax, best_gain = None, 0.0
        for ax in axes:
            v = df[ax].values[idxs]
            n1 = v.sum()
            n0 = len(v) - n1
            if n1 < 30 or n0 < 30:
                continue
            w_var = (n1 * np.var(yg[v == 1]) + n0 * np.var(yg[v == 0])) / len(yg)
            gain = 1.0 - w_var / tot_var
            if gain > best_gain:
                best_gain = gain
                best_ax = ax
        if best_ax is not None and best_gain >= min_delta_r2:
            v = df[best_ax].values[idxs]
            new_grp[idxs] = np.where(v == 1, f"{g_name}|S:{best_ax}=1", f"{g_name}|S:{best_ax}=0")
            splits_made.append((g_name, best_ax, len(idxs), best_gain * 100.0))

    return pd.Series(new_grp, index=df.index), n_unique_sparse, n_merged_cells, splits_made


