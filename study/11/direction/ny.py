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

def build_groups_static_dip(df, min_n=15):
    raw = df["dx"] + "|" + df["proc"]
    vc = raw.value_counts()
    valid = set(vc[vc >= min_n].index)
    grp = np.where(raw.isin(valid), raw, "COMP|" + df["dx_cat"])
    return pd.Series(grp, index=df.index)


def run_m1_salvage_benchmark(df):
    """Recover masked codes using the first two words of the code description."""
    sub = df.copy()
    sub["noisy_text"] = sub["dx_desc"].apply(lambda s: " ".join(s.lower().split()[:2]))
    sub["chan_tp"] = sub["noisy_text"] + "|" + sub["proc"]
    sub["chan_ta"] = sub["noisy_text"] + "|" + sub["age_group"].astype(str) + "|" + sub["gender"].astype(str)

    rng = np.random.default_rng(42)
    hosps = np.asarray(sub["hosp_id"].unique()).copy()
    rng.shuffle(hosps)
    unseen_h = set(hosps[:max(1, len(hosps)//5)])

    results = {}
    for mode, te_mask in [
        ("In-Network (20% Holdout)", rng.random(len(sub)) < 0.20),
        ("Unseen Hospitals Zero-Shot (20% Hosps)", sub["hosp_id"].isin(unseen_h).values),
    ]:
        tr = sub.loc[~te_mask]
        te = sub.loc[te_mask]

        # Score the modal code by its frequency divided by the total count plus one.
        def build_map(col):
            ct = tr.groupby([col, "dx"]).size().reset_index(name="c")
            tot = ct.groupby(col)["c"].sum()
            best = ct.sort_values(["c","dx"], ascending=[False,True]).drop_duplicates(col).set_index(col)
            best["prob"] = best["c"] / (tot.loc[best.index] + 1.0)
            return best["dx"].to_dict(), best["prob"].to_dict()

        m_tp_dx, m_tp_p = build_map("chan_tp")
        m_ta_dx, m_ta_p = build_map("chan_ta")
        m_t_dx, m_t_p = build_map("noisy_text")

        preds, confs = [], []
        for tp, ta, t in zip(te["chan_tp"], te["chan_ta"], te["noisy_text"]):
            cands = []
            if tp in m_tp_dx:
                cands.append((m_tp_p[tp], m_tp_dx[tp]))
            if ta in m_ta_dx:
                cands.append((m_ta_p[ta], m_ta_dx[ta]))
            if t in m_t_dx:
                cands.append((m_t_p[t], m_t_dx[t]))
            if cands:
                cands.sort(reverse=True)
                confs.append(cands[0][0])
                preds.append(cands[0][1])
            else:
                confs.append(0.0)
                preds.append("UNKNOWN")

        confs = np.array(confs)
        correct = (np.array(preds) == te["dx"].values).astype(float)
        acc_all = correct.mean() * 100.0
        gate = confs >= 0.70
        acc_gate = correct[gate].mean() * 100.0 if gate.any() else np.nan
        cov_gate = gate.mean() * 100.0

        bins = np.linspace(0, 1, 11)
        ece = 0.0
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (confs >= b0) & (confs < b1)
            if m.any():
                ece += m.mean() * abs(correct[m].mean() - confs[m].mean())
        results[mode] = {
            "N_Test": int(len(te)),
            "Acc_All_Pct": round(acc_all, 2),
            "Acc_Accepted_Tau070_Pct": round(acc_gate, 2),
            "Coverage_Tau070_Pct": round(cov_gate, 2),
            "ECE": round(ece, 4),
        }
    return results

def ridge_fit_predict(X_tr, y_tr, X_te, alpha=50.0):
    # Closed-form L2 Ridge with unpenalized intercept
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
    splits = []
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        splits.append((tr, te))
    return splits

def group_kfold_indices(groups, k=10, seed=42):
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    g_folds = np.array_split(uniq, k)
    splits = []
    for i in range(k):
        te_g = set(g_folds[i])
        te_mask = np.isin(groups, list(te_g))
        splits.append((np.where(~te_mask)[0], np.where(te_mask)[0]))
    return splits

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


