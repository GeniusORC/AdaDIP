import pandas as pd,numpy as np,os,time
from pathlib import Path
DATA=Path(os.getenv("ADADIP_DATA", "../../../AdaDIP_NC_Complete_Submission_Master_Package-2/04_Datasets_OpenAccess"))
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
    dx=pd.factorize(sub.icd10)[0]
    group=dx*4+np.digitize(sub.age_mid,[15,65,80])
    sites={k:np.where(sub.geo.values==k)[0] for k in sorted(sub.geo.unique())}
    def fit(t,v):
        z=y[t];d=dx[t];g=group[t]
        n=np.bincount(d,minlength=n_icd)
        parent=np.divide(np.bincount(d,z,minlength=n_icd),n,out=np.full(n_icd,z.mean()),where=n>0)
        m=(np.bincount(g,z,minlength=4*n_icd)+10*parent.repeat(4))/(np.bincount(g,minlength=4*n_icd)+10)
        pred,sm,*_=standardized_ridge_predict(X_all[t],y_log[t]-np.log(m[g].clip(.5)),X_all[v],20)
        return [parent[dx[v]],m[group[v]],m[group[v]].clip(.5)*np.exp(pred)*sm]
    from lightgbm import LGBMRegressor
    from scipy.sparse import csr_matrix,hstack
    mat=hstack([csr_matrix((np.ones(len(y)),(np.arange(len(y)),dx))),X_all],format='csr')
    def boost(t,v):
        model=LGBMRegressor(n_estimators=160,num_leaves=31,learning_rate=.08,n_jobs=1,random_state=42,verbosity=-1)
        model.fit(mat[t],y[t])
        return model.booster_.predict(mat[v],num_threads=1)
    rows=[]
    years=sub.TIME_PERIOD.to_numpy()
    country=sub.geo.to_numpy()
    for design in ['future']:
        for i,(c,all_c) in enumerate(sites.items()):
            if design=='future':
                train=all_c[years[all_c]<2021]
                test=all_c[years[all_c]==2021]
                if not len(train) or not len(test):continue
                source=np.where((country!=c)&(years<2021))[0]
            else:
                keys=(sub.icd10+'|'+sub.age+'|'+sub.sex).to_numpy()[all_c]
                blocks=np.random.default_rng(41+i).permutation(np.unique(keys))
                pick=np.isin(keys,blocks[:len(blocks)//5])
                test,train=all_c[pick],all_c[~pick]
                source=np.where(country!=c)[0]
            assert not np.intersect1d(test,train).size and not np.intersect1d(source,all_c).size
            v=np.r_[train,test]
            names=['Static','Age','AdaDIP','LightGBM']
            preds=fit(source,v)+[boost(source,v)]
            for repeat in range(5):
                perm=np.random.default_rng(7100+100*i+repeat).permutation(len(train))
                for f in [1,5,10,25,50,100]:
                    a=perm[:int(len(train)*f/100)]
                    local=train[a]
                    def record(method,p):
                        assert np.isfinite(p).all()
                        rows.append([design,c,repeat,f,len(source),len(train),len(a),len(test),method,np.mean(abs(y[test]-p))])
                    lp=fit(local,test)+[boost(local,test)]
                    for name,p,q in zip(names,preds,lp):
                        residual=y[local]-p[a]
                        # Same local correction for all imported estimators.
                        d=dx[local]
                        adj=np.bincount(d,weights=residual,minlength=n_icd)/(np.bincount(d,minlength=n_icd)+10.)
                        raw=p[len(train):]
                        corrected=(raw+adj[dx[test]]).clip(.5)
                        q=q.clip(.5)
                        counts=np.bincount(d,minlength=n_icd)[dx[test]]
                        record(name,corrected)
                        record('Local '+name,q)
                        record('Source '+name,raw.clip(.5))
                        record('Intercept '+name,(raw+residual.mean()).clip(.5))
                        record('Equal '+name,(q+corrected)/2)
                        for k in [5,10,20]:
                            w=counts/(counts+k)
                            record(str(k)+' '+name,(1-w)*corrected+w*q)
            print(design,c,flush=True)
            pd.DataFrame(rows,columns='design country repeat pct source available n test model MAE'.split()).to_csv('draws.csv',index=False)
run_europe_eurostat()
