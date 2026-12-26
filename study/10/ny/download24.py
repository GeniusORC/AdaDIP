import urllib.request, concurrent.futures, pandas as pd,time,io,hashlib
from pathlib import Path
def fetch(i):
 url=f'https://health.data.ny.gov/resource/sf4k-39ay.csv?%24limit=5000&%24offset={i}'
 for j in range(4):
  try:
   with urllib.request.urlopen(url,timeout=25) as f:b=f.read()
   d=pd.read_csv(io.BytesIO(b),dtype=str)
   assert len(d)==5000 and d.discharge_year.eq("2024").all()
   print(i,len(d),hashlib.sha256(b).hexdigest(),flush=True)
   return d
  except Exception as e:print(i,e,flush=True);time.sleep(j+1)
 raise RuntimeError(i)
with concurrent.futures.ThreadPoolExecutor(8) as pool:
 d=pd.concat(pool.map(fetch,range(0,2000000,250000)),ignore_index=True)
print(d.columns,len(d))
d=d.rename(columns={'health_service_area':'hospital_service_area'})[['hospital_service_area', 'permanent_facility_id', 'age_group', 'gender', 'length_of_stay', 'type_of_admission', 'discharge_year', 'ccsr_diagnosis_code', 'ccsr_diagnosis_description', 'ccsr_procedure_code', 'ccsr_procedure_description', 'apr_drg_code', 'apr_severity_of_illness_code', 'apr_medical_surgical', 'payment_typology_1', 'emergency_department_indicator', 'total_costs']]
d.to_csv('ny2024.csv.gz',index=False,compression={'method':'gzip','mtime':0})
