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


def main():
    data = Path(os.environ["ADADIP_DATA"])
    out = Path(os.environ["ADADIP_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    raw21, raw22 = [pd.read_csv(data / f"cohort1_us_ny_sparcs_{yr}_40k.csv.gz", low_memory=False)
                    for yr in (2021, 2022)]
    base = clean_sparcs(raw21)
    df = pd.concat([base, clean_sparcs(raw22)], ignore_index=True)
    hospital_validation(df, out)
    pd.DataFrame(run_m1_salvage_benchmark(df)).T.to_csv(out / "m1.csv")
    weight_update(base, raw22, out)


def weight_update(base, raw22, out):
    # For the update experiment do not derive eligibility thresholds from 2022.
    eligible = clean_sparcs(raw22, base.attrs["cap"])
    weights = base.groupby(build_groups_static_dip(base)).cost.mean()
    raw = eligible.dx+"|"+eligible.proc
    group = raw.where(raw.isin(weights.index), "COMP|"+eligible.dx_cat)
    fallback = base.cost.mean()
    print("base, eligible, cap, groups",len(base),len(eligible),base.attrs["cap"],len(weights))
    rows = []
    for seed in range(42,62):
        ids = np.random.default_rng(seed).permutation(len(eligible))
        u,t = np.split(ids,[len(ids)//2])
        assert not np.intersect1d(u,t).size
        update = eligible.iloc[u].groupby(group.iloc[u]).cost.mean().reindex(weights.index)
        drift = (update/weights-1).abs()
        test = eligible.cost.iloc[t]
        for delta in [np.inf,0.25,0.15,0.10,0.05,0]:
            refresh = update.notna() if delta==0 else drift.gt(delta)
            pred = group.iloc[t].map(weights.mask(refresh,update)).fillna(fallback)
            e = test-pred
            rows.append([seed,delta,len(u),len(t),update.notna().sum(),refresh.sum(),
                         100*(1-e.pow(2).sum()/(test-test.mean()).pow(2).sum()),e.abs().mean()])
    res = pd.DataFrame(rows,columns="seed delta n_update n_test common refreshed RIV_percent MAE".split())
    res.to_csv(out/"m4.csv",index=False)


def hospital_year_summary(d, out):
    rows = []
    for model in ('static','full','noSN','status_split_only','status_ridge_only'):
        event = d.cost > 2*d['LHOcost'+model]
        sites = event.groupby([d.year,d.hosp_id,d.is_safetynet]).agg(['mean','size'])
        for minimum in (1,50):
            selected = sites[sites['size'] >= minimum]
            rates = 100 * selected.groupby(level='is_safetynet')['mean'].mean()
            rows.append([model, minimum, len(selected), rates[1], rates[0], rates[1]-rates[0]])
    pd.DataFrame(rows,columns=['model','minimum_n','site_years','sn','other','gap']).to_csv(
        out / 'hospital_year.csv',index=False)


def hospital_validation(df, out):
    h=df.hosp_id.to_numpy()
    print(len(df),len(set(h)),df[df.is_safetynet==1].hosp_id.nunique(),flush=True)
    d=df[['year','hosp_id','cost','los','is_safetynet']].copy()
    raw=df.dx+'|'+df.proc
    a=df.dx+'|'+df.proc_cat
    b=df.dx+'|ANY'
    apr=df.apr_drg_code.astype(str)
    X=df[['is_severe','is_surg','is_elderly','is_emerg','is_ed','is_safetynet']].to_numpy(float)
    rows=[]
    for mode,folds in [('LHO',group_kfold_indices(h,5)),('CV',kfold_indices(len(h),10))]:
     for fold,(tr,te) in enumerate(folds):
        def valid(s):
            vc=s.iloc[tr].value_counts()
            return s.isin(vc[vc>=15].index)
        ok=valid(raw)
        static=raw.where(ok,'COMP|'+df.dx_cat)
        base=raw.where(ok,('M1|'+a).where(valid(a),('M2|'+b).where(valid(b),'M3|'+df.dx_cat)))
        for target in ['cost','los']:
            y=df['log_'+target].to_numpy()[tr]
            for sn in [True,False]:
                g,_,_,rules=build_groups_m2_merge_split(df.iloc[tr].reset_index(drop=True),'log_'+target,sn=sn)
                adapted=base.copy()
                ax=base.map({r[0]:r[1] for r in rules})
                for col in ax.dropna().unique():
                    idx=ax==col
                    adapted.loc[idx]=base[idx]+'|S:'+col+'='+df.loc[idx,col].astype(str)
                assert np.array_equal(adapted.iloc[tr].to_numpy(),g.to_numpy())
                models={'static':static,'M2':adapted,'full':adapted,'APR':apr,'APRsev':apr+'|S'+df.sev.astype(str)} if sn else {'noSN':adapted}
                if mode == "LHO" and target == "cost":
                    models["status_split_only" if sn else "status_ridge_only"] = adapted
                    if sn:
                        for penalty in (1, 5, 50, 100):
                            models[f"lambda_{penalty}"] = adapted
                for name,key in models.items():
                    m=pd.Series(y).groupby(key.iloc[tr].reset_index(drop=True)).mean()
                    z=key.map(m).fillna(y.mean()).to_numpy()
                    fit,pred=z[tr],z[te]
                    if name in ['full','noSN','status_split_only','status_ridge_only'] or name.startswith("lambda_"):
                        penalty = int(name.split("_")[1]) if name.startswith("lambda_") else 20
                        x=X[:,:-1] if name in ['noSN','status_split_only'] else X
                        u,v,_=ridge_fit_predict(x[tr],y-fit,x[te],penalty)
                        fit+=u
                        pred+=v
                    d.loc[te,mode+target+name]=np.exp(pred)*np.mean(np.exp(y-fit))-1
                    rows.append([mode,target,name,len(m)])
        d.loc[te,mode]=fold
     print(mode,flush=True)
    res=pd.DataFrame(rows,columns=['mode','target','name','groups']).groupby(['mode','target','name'])['groups'].median()
    assert d.groupby('hosp_id').LHO.nunique().max() == 1
    assert d.notna().all().all()
    hospital_year_summary(d, out)
    rng=np.random.default_rng(42)
    H=len(set(h))
    w=np.vstack([np.ones(H),rng.multinomial(H,np.ones(H)/H,10000)])
    def metrics(y,p):
        s=d.is_safetynet.values
        o=(y>2*p)
        n,t,t2,se,ae,n1,o1,o0=(w@pd.DataFrame(dict(n=np.ones(len(h)),t=y,t2=y*y,se=(y-p)**2,ae=abs(y-p),n1=s,o1=o*s,o0=o*(1-s))).groupby(h).sum().values).T
        r=o1/n1
        q=o0/(n-n1)
        return np.array([100*(1-se/(t2-t*t/n)),ae/n,r/q,100*r,100*q,100*(r-q)]).T
    vals={}
    for m,t,k in res.index:
     vals[m,t,k]=metrics(d[t].values,d[m+t+k].values)
    for t in ['cost','los']:
     vals['LHO',t,'delta']=vals['LHO',t,'full']-vals['LHO',t,'static']
    for label,i in [('point',0),('low',2.5),('high',97.5)]:
     tab=pd.DataFrame({k:v[0] if not i else np.nanpercentile(v[1:],i,axis=0) for k,v in vals.items()},index=['RIV','MAE','ratio','sn','other','gap']).T
     tab['groups']=res
     tab.index.names=['mode','target','model']
     tab.to_csv(out/(label+'.csv'))



if __name__ == "__main__":
    main()
