import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
subprocess.run([sys.executable,str(root/'scripts/paired_spatial_transcription_analysis.py')],cwd=root,check=True)
subprocess.run([sys.executable,str(root/'scripts/paired_spatial_transcription_cluster_intervals.py')],cwd=root,check=True)
subprocess.run([sys.executable,str(root/'scripts/paired_spatial_transcription_batch_bootstrap.py')],cwd=root,check=True)
subprocess.run([sys.executable,str(root/'scripts/paired_spatial_transcription_circular_shift.py')],cwd=root,check=True)
subprocess.run([sys.executable,'-m','unittest','discover','-s','scripts','-p','test_paired_spatial_transcription.py'],cwd=root,check=True)



