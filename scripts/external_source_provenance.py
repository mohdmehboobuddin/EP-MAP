from __future__ import annotations
import json
from datetime import date
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'external_validation'
AUDIT=OUT/'source_file_audit.json'
FILES_META={
 '5s_340kb_Ce_Cp_None.csv':('Yang et al. 2026','control, file-defined 340 kb Ce/Cp condition'),
 '5s_340kb_Ce_Cp_IAA.csv':('Yang et al. 2026','IAA-perturbed, file-defined 340 kb Ce/Cp condition; detailed biological mapping deferred to cited source'),
 '5s_340kb_Ce_Cp_noE_None.csv':('Yang et al. 2026','noE, file-defined 340 kb Ce/Cp condition'),
 '5s_170kb_None.csv':('Yang et al. 2026','file-defined 170 kb condition'),
 '0p5s_170kb_None.csv':('Yang et al. 2026','file-defined 170 kb high-cadence condition, added under protocol addendum v1.2'),
 'Adjacent_HighFreq_QC.csv':('Sabaté et al. 2025','quality-filtered high-frequency adjacent-anchor spatial trajectories'),
 'Adjacent_QC.csv':('Sabaté et al. 2025','quality-filtered standard-cadence adjacent-anchor spatial trajectories'),
 'tracks.csv':('Tünnermann et al. 2026','processed transcription reporter track table with source spotdetected calls'),
}

def main():
 a=json.loads(AUDIT.read_text(encoding='utf-8-sig'))
 rows=a['valid_csv_files']
 if len(rows)!=8 or a['publisher_md5_mismatches'] or not a['within_download_budget']:
  raise SystemExit('provenance finalization refused: acquisition inventory does not pass integrity and budget gates')
 for r in rows:
  r['retrieval_date_local']=date.today().isoformat()
  r['retrieval_method']='manually downloaded by user through ordinary Windows PowerShell; independently audited locally'
  r['provenance_status']='verified local CSV; publisher MD5 compared as recorded in source_file_audit'
 acquisition={
  'phase':'5.5','destination':'data/raw/external/','recorded_date':date.today().isoformat(),
  'budget_bytes':a['download_budget_bytes'],'total_bytes':a['total_valid_csv_bytes'],
  'remaining_bytes':a['download_budget_remaining_bytes'],'within_budget':a['within_download_budget'],
  'all_expected_files_present':not bool(a['missing_expected_files']),
  'all_csvs_parse':not bool(a['invalid_or_unreadable_files']),
  'publisher_md5_mismatches':a['publisher_md5_mismatches'],
  'files':[{k:r.get(k) for k in ['dataset','relative_path','filename','bytes','source_url','publisher_md5_expected','publisher_md5_actual','publisher_md5_match','publisher_checksum_source','sha256','csv_rows_excluding_header','column_count','delimiter','retrieval_date_local','retrieval_method']} for r in rows],
  'license_notes':{
   'yang_20293143':'Zenodo record metadata reports CC BY 4.0; verify applicable license in current record before redistribution.',
   'tunnermann_17572944':'Zenodo record metadata reports CC BY 4.0.',
   'sabate_16949930':'Current final-record license metadata was not independently retrieved in this environment. Local MD5s match publisher entries for identical filenames at older record 15723942; do not infer the final record license from that match.'
  },
  'historical_note':'Earlier network failures and the prior zero-file preflight are preserved in historical report/log artifacts; user local acquisition supersedes their acquisition status.'}
 (OUT/'acquisition_manifest.json').write_text(json.dumps(acquisition,indent=2),encoding='utf-8')
 studies=[]
 spec={
  'yang_20293143':{'paper':'Yang et al. 2026','paper_doi':'10.64898/2026.06.21.733446','record_doi':'10.5281/zenodo.20293143','record_url':'https://zenodo.org/records/20293143','license':'CC BY 4.0 (record metadata)','system':'engineered mouse ESC paired enhancer/promoter fluorescent-label coordinates and MS2 reporter trajectories, per source record/article','eligibility':'A: paired spatial and continuous reporter signal; no binary call supplied in selected CSVs','cadence':'nominal 5 s or 0.5 s; independently verified from actual timestamps','unit':'identifier trajectory; biological replicate ID not present in selected files'},
  'sabate_16949930':{'paper':'Sabaté et al. 2025','paper_doi':'10.1038/s41588-025-02406-9','record_doi':'10.5281/zenodo.16949930','record_url':'https://zenodo.org/records/16949930','license':'not independently verified for this final record','system':'quality-filtered adjacent TAD-anchor fluorescent-label spatial trajectories; not enhancer-promoter transcription pairs','eligibility':'B: spatial-only','cadence':'nominal 9 s and 30 s; independently verified from frame indices and source documentation','unit':'Track_pair trajectory; biological replicate mapping unavailable'},
  'tunnermann_17572944':{'paper':'Tünnermann et al. 2026','paper_doi':'10.1038/s41588-026-02676-x','record_doi':'10.5281/zenodo.17572944','record_url':'https://zenodo.org/records/17572944','license':'CC BY 4.0 (record metadata)','system':'source-reported transcription reporter trajectories','eligibility':'C: transcription-only','cadence':'30 s nominal from source methods; record has frame index but no direct timestamp','unit':'unique_id track nested in clone; clone not assumed biological replicate'}
 }
 for dataset,s in spec.items():
  fs=[r for r in rows if r['dataset']==dataset]
  s.update({'local_files':[{'filename':r['filename'],'path':r['relative_path'],'bytes':r['bytes'],'rows':r['csv_rows_excluding_header'],'columns':r['column_count'],'delimiter':r['delimiter'],'sha256':r['sha256'],'publisher_md5':r['publisher_md5_actual'],'source_url':r['source_url']} for r in fs]})
  studies.append(s)
 registry={'phase':'5.5','as_of':date.today().isoformat(),'status':'local acquisition verified; study-stratified analyses completed; biological replicate constraints retained','download_budget_bytes':a['download_budget_bytes'],'actual_total_bytes':a['total_valid_csv_bytes'],'studies':studies,'interpretation':'No external mechanism labels assigned; no pooling of incompatible studies; Yang binary event outputs unavailable from the selected CSV fields.'}
 (OUT/'dataset_registry.json').write_text(json.dumps(registry,indent=2),encoding='utf-8')
 print(f'Wrote acquisition manifest and verified dataset registry for {len(rows)} CSVs, {a["total_valid_csv_bytes"]} bytes.')
if __name__=='__main__': main()
