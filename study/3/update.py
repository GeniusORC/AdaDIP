from ny import *
out=Path(os.environ['ADADIP_OUT'])
a,b=[pd.read_csv(Path(os.environ['ADADIP_DATA'])/f'cohort1_us_ny_sparcs_{yr}_40k.csv.gz',low_memory=False) for yr in (2021,2022)]
base=clean_sparcs(a);eligible=clean_sparcs(b,base.attrs['cap'])
weights=base.groupby(build_groups_static_dip(base)).cost.mean()
raw=eligible.dx+'|'+eligible.proc
group=raw.where(raw.isin(weights.index),'COMP|'+eligible.dx_cat)
rows=[]
def test(place,seed,t,u,v,w):
    stat=pd.DataFrame({'y':v,'g':u}).groupby('g').y.agg(['size','mean']).reindex(w.index)
    drift=(stat['mean']/w-1).abs()>.15
    for name,m in [('Frozen',w),('All',stat['mean']),('Threshold',stat['mean'].where(drift)),('Min30',stat['mean'].where(drift&(stat['size']>=30)))]+[('Shrink'+str(k),(stat['mean']*stat['size']+k*w)/(stat['size']+k)) for k in [10,30,100,300]]:
        p=t.g.map(m.fillna(w)).fillna(t.attrs['fallback']);e=t.y-p
        rows.append([place,seed,name,len(t),100*(1-e.pow(2).sum()/(t.y-t.y.mean()).pow(2).sum()),e.abs().mean()])
for seed in range(42,62):
    u,v=np.split(np.random.default_rng(seed).permutation(len(eligible)),2)
    t=pd.DataFrame({'g':group.iloc[v],'y':eligible.cost.iloc[v]});t.attrs['fallback']=base.cost.mean()
    test('NY',seed,t,group.iloc[u],eligible.cost.iloc[u],weights)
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
    data=pd.DataFrame({'g':sub.icd10,'y':y,'year':sub.TIME_PERIOD})
    a,u,t=[data[data.year==i] for i in [2019,2020,2021]]
    t.attrs['fallback']=a.y.mean()
    test('EU',2021,t,u.g,u.y,a.groupby('g').y.mean())
run_europe_eurostat()
res=pd.DataFrame(rows,columns='place seed method n RIV MAE'.split())
res.to_csv(out/'updates.csv',index=False)
print(res.groupby(['place','method'])[['RIV','MAE']].mean())
