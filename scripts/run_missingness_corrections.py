from __future__ import annotations
import hashlib,json,platform,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/missingness_corrections';OUT.mkdir(parents=True,exist_ok=True)
SCRIPT=ROOT/'scripts';PY=ROOT/'.venv/Scripts/python.exe'
EXPECTED=['source_hashes_before','reference_interval_audit','temporal_retention_and_profiles','missingness_schemes_direction_convergence','corrected_combined_factorial_and_interactions','dependence_aware_uncertainty','figures','report','automated_tests','source_hashes_after']
def hash_files():
 ans={}
 for p in sorted((ROOT/'data/raw').glob('elife-41769-supp*-v1.csv')):
  h=hashlib.sha256()
  with p.open('rb') as f:
   for block in iter(lambda:f.read(1<<20),b''):h.update(block)
  ans[p.name]={'bytes':p.stat().st_size,'sha256':h.hexdigest()}
 return ans
def versions():
 code='import json,numpy,pandas,scipy,matplotlib,sklearn,statsmodels,requests;print(json.dumps({m.__name__:m.__version__ for m in [numpy,pandas,scipy,matplotlib,sklearn,statsmodels,requests]}))'
 return json.loads(subprocess.check_output([str(PY),'-c',code],cwd=ROOT,text=True))
def main():
 sys.path.insert(0,str(SCRIPT))
 import missingness_corrections_core as core
 import missingness_corrections_visualization as viz
 import missingness_corrections_report as rep
 start=time.time();before=hash_files();stages={};logs=[]
 def stage(name,fn):
  t=time.perf_counter();fn();stages[name]={'status':'complete','seconds':round(time.perf_counter()-t,3)};logs.append(f'{name}: complete ({stages[name]["seconds"]} s)')
 stages['source_hashes_before']={'status':'complete'}
 d=core.load();events=core.reference_events(d)
 stage('reference_interval_audit',lambda:events.to_csv(OUT/'verified_reference_event_intervals.csv',index=False))
 stage('temporal_retention_and_profiles',lambda:core.temporal_audit(d,events))
 stage('missingness_schemes_direction_convergence',lambda:core.missingness_audit(d))
 stage('corrected_combined_factorial_and_interactions',lambda:core.combined_audit(d))
 stage('dependence_aware_uncertainty',lambda:core.dependence_bootstrap_audit(d))
 stage('figures',viz.main)
 stage('report',rep.main)
 prior_complete=all(stages.get(k,{}).get('status')=='complete' for k in EXPECTED[:8])
 interim={'expected_stages':EXPECTED,'stages':stages,'all_analysis_stages_complete':prior_complete,'master_seed':41769,'source_hashes_before':before,'run_started_utc':datetime.now(timezone.utc).isoformat()}
 (OUT/'execution_manifest.json').write_text(json.dumps(interim,indent=2),encoding='utf-8')
 proc=subprocess.run([str(PY),str(SCRIPT/'test_missingness_corrections.py')],cwd=ROOT,text=True,capture_output=True)
 stages['automated_tests']={'status':'complete' if proc.returncode==0 else 'failed','stdout':proc.stdout,'stderr':proc.stderr,'exit_code':proc.returncode};logs.append('automated_tests: '+('complete' if proc.returncode==0 else 'failed'))
 after=hash_files();stages['source_hashes_after']={'status':'complete' if before==after else 'failed'}
 try: commit=subprocess.check_output(['git','-C',str(ROOT/'literature/2018_eLife_Alexander_et_al'),'rev-parse','HEAD'],text=True).strip()
 except Exception:commit='unavailable'
 result={'run_utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),'packages':versions(),'repository_commit':commit,'master_seed':41769,'expected_stages':EXPECTED,'stages':stages,'all_analysis_stages_complete':all(stages.get(k,{}).get('status')=='complete' for k in EXPECTED if k not in ['automated_tests','source_hashes_after']),'tests_passed':proc.returncode==0,'source_hashes_before':before,'source_hashes_after':after,'source_hashes_unchanged':before==after,'total_seconds':round(time.time()-start,3)}
 result['all_expected_stages_complete']=all(stages.get(k,{}).get('status')=='complete' for k in EXPECTED)
 (OUT/'execution_manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 (ROOT/'logs/missingness_corrections_run.log').write_text('EP-MAP Phase 5.2B run\n'+'\n'.join(logs)+'\n'+proc.stdout+'\n'+proc.stderr,encoding='utf-8')
 print(json.dumps(result,indent=2))
 if not result['all_expected_stages_complete'] or not result['source_hashes_unchanged']:sys.exit(1)
if __name__=='__main__':main()
