from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parents[1]
for s in ['empirical_baseline_cohort_validation.py','empirical_baseline_baseline_reproduction.py','empirical_baseline_burst_alignment.py','empirical_baseline_statistical_validation.py','empirical_baseline_missingness_sensitivity.py']:
 subprocess.run([sys.executable,str(root/'scripts'/s)],cwd=root,check=True)
