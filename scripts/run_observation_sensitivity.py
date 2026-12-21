from __future__ import annotations
import hashlib, json, os, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON=ROOT/'.venv/Scripts/python.exe'
SCRIPTS=['observation_sensitivity_reference.py','observation_sensitivity_temporal.py','observation_sensitivity_spatial_noise.py','observation_sensitivity_missingness.py','observation_sensitivity_reporter_sensitivity.py','observation_sensitivity_combined.py','observation_sensitivity_visualization.py','observation_sensitivity_report.py','test_observation_sensitivity.py']
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def manifest():
 return {p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted((ROOT/'data/raw').glob('elife-41769-supp*.csv'))}
def main():
 before=manifest();log=[]
 env=os.environ.copy();env['PYTHONHASHSEED']='0'
 for name in SCRIPTS:
  cmd=[str(PYTHON),str(ROOT/'scripts'/name)]
  proc=subprocess.run(cmd,cwd=ROOT,env=env,text=True,capture_output=True)
  log.append({'command':' '.join(cmd),'exit_code':proc.returncode,'stdout':proc.stdout,'stderr':proc.stderr})
  if proc.returncode:break
 after=manifest()
 commit=subprocess.check_output(['git','-C',str(ROOT/'literature/2018_eLife_Alexander_et_al'),'rev-parse','HEAD'],text=True).strip()
 packages={}
 check=subprocess.run([str(PYTHON),'-c','import json,numpy,pandas,scipy,matplotlib,sklearn,statsmodels,requests; print(json.dumps({m.__name__:m.__version__ for m in [numpy,pandas,scipy,matplotlib,sklearn,statsmodels,requests]}))'],cwd=ROOT,text=True,capture_output=True)
 if check.returncode==0:packages=json.loads(check.stdout)
 result={'run_utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),'packages':packages,'repository_commit':commit,'master_seed':41769,'source_hashes_before':before,'source_hashes_after':after,'source_hashes_unchanged':before==after,'steps':log,'all_steps_succeeded':all(x['exit_code']==0 for x in log)}
 out=ROOT/'results/observation_sensitivity/run_manifest.json';out.write_text(json.dumps(result,indent=2),encoding='utf-8')
 logpath=ROOT/'logs/observation_sensitivity_run.log';logpath.write_text('\n'.join(f"{x['command']}\nexit={x['exit_code']}\n{x['stdout']}\n{x['stderr']}" for x in log),encoding='utf-8')
 print(json.dumps(result,indent=2))
 if not result['all_steps_succeeded'] or not result['source_hashes_unchanged']:sys.exit(1)
if __name__=='__main__':main()

