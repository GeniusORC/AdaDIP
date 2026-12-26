from labels import codes
import pandas as p
d=p.read_csv('full.csv',low_memory=False)
cols=['REF_AREA','TIME_PERIOD','DIAGNOSTIC_TYPE']
assert not d.duplicated(cols).any() and set(d.UNIT_MEASURE)=={'D'} and set(d.DIAGNOSTIC_TYPE)<=codes.keys()
s=d.set_index(cols).OBS_VALUE.sort_index()
old=p.read_csv('reference.csv').set_index(cols).OBS_VALUE.sort_index()
p.testing.assert_series_equal(old,s[s.index.get_level_values(1).isin([2019,2020,2021])])
print(len(d),len(old),d.TIME_PERIOD.max())
p.Series({k:codes[k] for k in sorted(d.DIAGNOSTIC_TYPE.unique())}).to_csv('labels.csv')
eu='AUT BEL CHE CYP CZE DEU ESP FIN FRA HRV HUN IRL ISL ITA LTU LVA MLT NLD NOR POL PRT ROU SRB SWE SVN SVK'.split()
d=d[d.DIAGNOSTIC_TYPE.str.fullmatch(r'DICD[A-Z]\d{3}')&~d.DIAGNOSTIC_TYPE.str.endswith('00')&d.OBS_VALUE.between(.5,120)].copy()
d['flag']=d[['OBS_STATUS','OBS_STATUS2','OBS_STATUS3']].notna().any(axis=1)
d.groupby(['REF_AREA','TIME_PERIOD']).agg(n=('OBS_VALUE','size'),flags=('flag','sum')).to_csv('coverage.csv')
for mode in ['historical','later','later_clean']:
 x=d[~d.flag] if mode=='later_clean' else d
 a=x[x.REF_AREA.isin(eu)]
 b=x[~x.REF_AREA.isin(eu)].copy()
 if mode=='historical':
  keys=['TIME_PERIOD','DIAGNOSTIC_TYPE']
  b['base']=b.TIME_PERIOD.map(a.groupby('TIME_PERIOD').OBS_VALUE.mean())
 else:
  keys=['DIAGNOSTIC_TYPE']
  a=a[a.TIME_PERIOD.between(2019,2021)]
  b=b[b.TIME_PERIOD>=2022].copy()
  b['base']=a.OBS_VALUE.mean()
 z=a.groupby(keys+['REF_AREA']).OBS_VALUE.mean().groupby(level=list(range(len(keys)))).agg(['mean','median','count'])
 b=b.merge(z[z['count']>=10],on=keys)
 for k in ['mean','median','base']:b[k+'_error']=(b[k]-b.OBS_VALUE).abs()
 b.to_csv(mode+'_cells.csv',index=False)
 t=b.groupby('REF_AREA').agg(n=('OBS_VALUE','size'),first=('TIME_PERIOD','min'),last=('TIME_PERIOD','max'),baseline=('base_error','mean'),mae=('mean_error','mean'),median_mae=('median_error','mean'))
 t.to_csv(mode+'.csv')
 print(mode,len(t),len(b),t.iloc[:,3:].mean().round(3).to_dict(),(t.mae<t.baseline).sum(),t.index.tolist())
 if mode=='historical':print(t.loc[['TUR','DNK','GRC','LUX','USA']])
