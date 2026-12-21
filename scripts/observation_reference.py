import json
import numpy as np
from observation_sensitivity_metrics import load_focal, reference, paired_effect, boot_ci, stable_seed, OUT

def main():
    d, result = reference()
    paired = paired_effect(d)
    result['paired_effect_locus_bootstrap_95ci_nm'] = [x * 1000 for x in boot_ci(paired.difference.to_numpy(), 'reference-paired', n=10000)]
    loci = d.dropna(subset=['Corrected_XYZ_Distance_um']).groupby(['Batch','Locus_ID']).agg(distance=('Corrected_XYZ_Distance_um','mean'),active=('Active_Transcribing','max'))
    a=loci.loc[loci.active,'distance'].to_numpy(); i=loci.loc[~loci.active,'distance'].to_numpy()
    rng=np.random.default_rng(stable_seed('reference-active'))
    draw=np.array([rng.choice(a,len(a),replace=True).mean()-rng.choice(i,len(i),replace=True).mean() for _ in range(10000)])
    result['active_minus_inactive_locus_bootstrap_95ci_nm']=[float(np.quantile(draw,.025)*1000),float(np.quantile(draw,.975)*1000)]
    result['bootstrap_resamples']=10000
    (OUT/'reference_baseline.json').write_text(json.dumps(result,indent=2,default=lambda x: x.item() if hasattr(x,"item") else str(x)))
if __name__=='__main__':main()

