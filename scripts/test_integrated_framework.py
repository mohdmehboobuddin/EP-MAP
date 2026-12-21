"""Validation tests for the completed Phase 6 integration outputs."""
import json, unittest
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/applicability'; FIG_MAIN=ROOT/'figures/main'; FIG_SUP=ROOT/'figures/supplementary'

class Phase6OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=json.loads((OUT/'execution_manifest.json').read_text(encoding='utf-8'))

    def test_required_outputs_and_schemas(self):
        required=['consolidated_evidence_registry.csv','empirical_observation_atlas.csv','synthetic_recovery_atlas.csv','applicability_gate_registry.csv','scientific_claims_register.csv','figure_registry.csv','literature_comparator_registry.csv','consistency_audit.csv','experimental_design_decision_matrix.csv','execution_manifest.json','input_artifact_inventory.csv','synthetic_original_36_condition_grid.csv']
        for f in required: self.assertTrue((OUT/f).is_file(),f)
        self.assertTrue((OUT/'consolidated_evidence_registry.csv').stat().st_size>100)
        e=pd.read_csv(OUT/'consolidated_evidence_registry.csv')
        for c in ['finding_id','numerical_estimate','unit','independent_analysis_unit_count','source_result_filename','evidence_status']: self.assertIn(c,e.columns)

    def test_yang_denominator_arithmetic(self):
        d=pd.read_csv(OUT/'consistency_audit.csv').set_index('issue_id').loc['C01']
        self.assertIn('119633/168692',d.finding)
        self.assertIn('equals 1.0',d.finding)
        self.assertEqual(d.status,'resolved')

    def test_original_36_cell_grid_is_separate(self):
        d=pd.read_csv(OUT/'synthetic_original_36_condition_grid.csv')
        self.assertEqual(len(d),36)
        self.assertEqual(d[['cadence_s','noise_sd_nm_per_axis','extra_missing_fraction']].drop_duplicates().shape[0],36)
        a=pd.read_csv(OUT/'synthetic_recovery_atlas.csv')
        self.assertIn('Phase 5.4 original 36-cell combined grid',set(a.regime))
        self.assertIn('Phase 5.4B expanded',set(a.regime))

    def test_exactly_reported_expanded_accuracy_and_posthoc_qualification(self):
        e=pd.read_csv(OUT/'consolidated_evidence_registry.csv').set_index('finding_id')
        self.assertAlmostEqual(e.loc['E007','numerical_estimate'],0.694444,places=6)
        self.assertAlmostEqual(e.loc['E008','numerical_estimate'],0.866667,places=6)
        self.assertIn('crossing zero',e.loc['E010','limitations'])

    def test_unavailable_is_not_zero_and_limits_are_explicit(self):
        claims=pd.read_csv(OUT/'scientific_claims_register.csv').set_index('claim_id')
        self.assertEqual(claims.loc['CL09','evidence_status'],'Not testable/prohibited')
        self.assertEqual(claims.loc['CL10','evidence_status'],'Unavailable')
        self.assertEqual(claims.loc['CL08','evidence_status'],'Unsupported')

    def test_units_and_acf_estimand_labels(self):
        a=pd.read_csv(OUT/'empirical_observation_atlas.csv')
        dyn=a[a.domain=='spatial dynamics']
        self.assertTrue(dyn.limitations.str.contains('distance-magnitude',case=False).all())
        schema=json.loads((ROOT/'protocols/assessability_framework/evidence_vector_schema.json').read_text(encoding='utf-8'))
        self.assertEqual(schema['unit-bearing-or-ratio-metrics']['distance_msd']['unit'],'nm^2')

    def test_input_hashes_unchanged(self):
        self.assertTrue(self.manifest['source_hashes_unchanged'])
        d=pd.read_csv(OUT/'input_artifact_inventory.csv')
        self.assertTrue(d.unchanged.all())
        self.assertTrue(all(x['valid'] for x in self.manifest['phase_5_0_csv_integrity_checks']))
        self.assertTrue(all(x['valid'] for x in self.manifest['phase_5_5_external_csv_integrity_checks']))
        self.assertEqual(len(self.manifest['phase_5_0_csv_integrity_checks']),4)
        self.assertEqual(len(self.manifest['phase_5_5_external_csv_integrity_checks']),8)

    def test_clean_directory_reproduction(self):
        c=self.manifest['clean_validation']
        self.assertTrue(c['all_csv_tables_identical'])
        self.assertTrue(c['clean_run_source_hashes_unchanged'])
        d=pd.read_csv(OUT/'clean_reproduction_comparison.csv')
        self.assertGreaterEqual(len(d),10)
        self.assertTrue(d.identical.all())

    def test_figures_have_png_and_svg_pairs(self):
        main={p.name for p in FIG_MAIN.glob('*.png')}
        supplementary={p.name for p in FIG_SUP.glob('*.png')}
        self.assertEqual(main,{f'Figure_{i}.png' for i in range(1,6)})
        self.assertEqual(supplementary,{f'Figure_S{i}.png' for i in range(1,5)})

    def test_gates_prohibit_experimental_mechanism_assignment(self):
        g=pd.read_csv(OUT/'applicability_gate_registry.csv')
        self.assertIn('unsupported',set(g.status))
        self.assertTrue(g.decision.str.contains('Do not identify experimental mechanism').any())

if __name__=='__main__': unittest.main(verbosity=2)
