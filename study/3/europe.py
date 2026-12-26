from external import *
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
    rows=[]
    def score(t,v,c,r,k,design):
        assert len(t)==len(np.unique(t)) and not np.isin(t,v).any()
        for model,p in zip(['Static','Age','AdaDIP'],fit(t,v)):
            rows.append([c,r,k,design,len(t),len(v),model,riv_score(y[v],p),np.mean(abs(y[v]-p))])
    for j,(c,v) in enumerate(sites.items()):
        for r in range(10):
            rng=np.random.default_rng(3400+j*100+r)
            order=rng.permutation([a for a in sites if a!=c])
            shuffled=[rng.permutation(sites[a]) for a in order]
            for k in [1,3,5,10,15,20,25]:
                if k<25 or r==0:score(np.concatenate(shuffled[:k]),v,c,r,k,'All')
                score(np.concatenate([w[:3000//k] for w in shuffled[:k]]),v,c,r,k,'Fixed')
        print(c,flush=True)
    yr=sub.TIME_PERIOD.values
    for last in [2019,2020]:
        score(np.where(yr<=last)[0],np.where(yr==last+1)[0],'Pooled',0,last,'Forward')
    df=pd.DataFrame(rows,columns='country repeat k design train test model RIV MAE'.split())
    df.to_csv(OUT_DIR/'country_runs.csv',index=False)
    avg=df.groupby(['design','k','country','model'])[['train','RIV','MAE']].mean().reset_index()
    avg.to_csv(OUT_DIR/'country_means.csv',index=False)
    avg.groupby(['design','k','model'])[['train','RIV','MAE']].mean().to_csv(OUT_DIR/'curve.csv')
run_europe_eurostat()
