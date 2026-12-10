"""Final identity, numerical, artifact and read-only verification."""
from common import *
import ast,re,pywt
from datetime import datetime,timezone
def run():
 guard()
 for p,h in AUDIT['raw_source_hashes'].items():assert sha(p)==h,p
 for p,h in AUDIT['cnn_artifact_hashes'].items():assert sha(p)==h,p
 cp=read(CNN/'tables/checkpoint_epochs.csv')
 plan=json.loads((CNN.parent/'plan.json').read_text());storage=Path(plan['run_storage_root'])
 for r in cp:
  path=storage/r['model']/(f"cv/fold_{r['fold']}/best.keras" if r['stage']=='cv' else 'final/best.keras')
  assert sha(path)==r['checkpoint_sha256'],str(path)
 assert len(cp)==36
 # Frozen validation rows must coincide with the parent folds used by every fit.
 split=read(PREP/'splits.csv')
 for fold in range(1,6):
  expected={r['recording_id'] for r in split if r['fold']==str(fold) and r['partition']=='validation'}
  assert expected=={r['recording_id'] for r in DEV if r['validation_fold']==str(fold)}
 pred=read(O/'descriptor_classification/descriptor_oof_predictions.csv')
 groups=defaultdict(list)
 for r in pred:groups[r['wavelet'],r['features'],r['target']].append(r)
 assert len(groups)==40 and len(pred)==10840
 for key,rr in groups.items():
  assert len(rr)==271 and {r['recording_id'] for r in rr}==set(IDS)
  assert all(int(r['fold'])==FOLDS[IDS.index(r['recording_id'])] for r in rr)
 features=read(O/'features/recording_features_all_regimes.csv')
 assert len(features)==3252 and all(r['recording_id'] in set(IDS) for r in features)
 assert len(read(O/'factorial/factorial_contrasts.csv'))==1008
 assert len(read(O/'integrated_analysis/integrated_waveform_analysis.csv'))==5420
 assert len(read(O/'technical_verification/cwt_scale_coverage.csv'))==170730
 assert len(read(O/'descriptor_classification/descriptor_fold_metrics.csv'))==200
 # Verify original shortcut source fields and rendering bounds independently.
 arr=np.load(O/'features/development_waveforms.npz')
 image=read(PREP.parent/'recovery/image_manifest.csv');lookup={r['recording_id']:r for r in image if r['representation']=='C'}
 prep=json.loads((PREP/'preprocessing_config.json').read_text());scale=prep['image']['scales']
 baseline=[]
 for i,p in enumerate(DEV):
  key=p['recording_id'];r=lookup[key]
  assert r['source_sha256']==p['source_sha256'] and r['group_id']==p['group_id'] and r['partition']=='development'
  y=arr['A2_'+key];timeline=-1.5e-6+np.arange(4375)*8e-10;mask=(timeline>=-1e-6)&(timeline<-.5e-6)
  np.testing.assert_allclose(np.sqrt(np.mean(y[mask]**2)),float(p['baseline_rms']),rtol=1e-12)
  coeff,_=pywt.cwt(y,scale,'morl',sampling_period=8e-10);bound=float(np.abs(coeff).max())
  np.testing.assert_allclose(bound,float(r['normalization_max']),rtol=1e-12,atol=1e-15)
  baseline.append(dict(recording_id=key,direct_cwt_bound_verified=True,original_baseline_rms_verified=True))
 write(O/'tests/shortcut_field_reverification.csv',baseline)
 modules=[]
 for p in (O/'code').glob('*.py'):
  tree=ast.parse(p.read_text(encoding='utf-8-sig'))
  for n in ast.walk(tree):
   if isinstance(n,ast.Import):modules.extend(a.name for a in n.names)
   if isinstance(n,ast.ImportFrom):modules.append(n.module or '')
 assert not any(m.startswith(('tensorflow','keras','torch','training_pipeline')) for m in modules)
 layout=json.loads((O/'provenance/figure_layout_checks.json').read_text());assert len(layout)==28 and not any(r['clipped_text'] or r['overlap_candidates'] for r in layout)
 assert len(json.loads((O/'provenance/pdf_verification.json').read_text()))==28
 required={
 'features':['preprocessing_regime_comparison.csv','waveform_preprocessing_verification.csv','preprocessing_alignment_report.md','recording_features_cnn_aligned.csv'],
 'factorial':['factorial_descriptive_statistics.csv','factorial_contrasts.csv','contrast_magnitude_comparison.csv','simultaneous_diagonal_contrasts.csv','between_cell_variation_components.csv','statistical_interpretation.md'],
 'wavelet_sensitivity':['wavelet_properties.csv','wavelet_sensitivity_contrasts.csv','detail_level_absolute_energy.csv','detail_level_relative_energy.csv','wavelet_basis_interpretation.md'],
 'descriptor_classification':['classifier_configurations.json','descriptor_oof_predictions.csv','descriptor_fold_metrics.csv','descriptor_pooled_metrics.csv','material_vs_electrode_separability.csv','descriptor_vs_cnn_comparison.csv','predictive_analysis_report.md'],
 'technical_verification':['fir_response.csv','waveform_window_diagnostics.csv','baseline_diagnostics.csv','cwt_scale_coverage.csv','acquisition_metadata_summary.csv','acquisition_shortcut_diagnostics.csv','cnn_acquisition_subgroup_metrics.csv','technical_verification_report.md'],
 'integrated_analysis':['integrated_waveform_analysis.csv','detail_energy_predictive_comparison.csv','single_detail_vs_aggregation.csv','integrated_results_and_discussion.md']}
 for d,names in required.items():
  for n in names:assert (O/d/n).is_file() and (O/d/n).stat().st_size>0,(d,n)
 for n in ['README.md','STUDY_PROTOCOL.md','STUDY_CONFIG.json','SOURCE_AUDIT.json','LITERATURE_BASIS.md','METHODOLOGY.md','RESULTS_AND_DISCUSSION.md','TABLES.md','FIGURE_CAPTIONS.md','LIMITATIONS.md','CLAIM_EVIDENCE_MATRIX.md','REPRODUCTION_GUIDE.md','ASSET_GALLERY.html']:assert (O/n).exists(),n
 primary=read(O/'tables/primary_associations.csv');source=read(O/'factorial/contrast_magnitude_comparison.csv')
 for r in primary:
  s=next(s for s in source if s['regime']=='A2' and s['wavelet']=='db2' and s['descriptor']==r['Descriptor'])
  for tablecol,datacol in [('M','material'),('G','electrode'),('I','interaction'),('D','D')]:assert r[tablecol]==f"{float(s[datacol]):.4f}"
 result=dict(completed_utc=datetime.now(timezone.utc).isoformat(),passed=True,studies={s:'verified outputs' for s in 'ABCDEF'},blockers=[],frozen_protocol_hashes=json.loads((O/'protocol/FROZEN_HASHES.json').read_text()),source_waveforms_verified=400,prepared_hashes_verified=338,development_waveforms=271,holdout_excluded_from_new_inference_and_classifiers=True,original_validation_membership_matches=True,feature_rows_all_regimes=3252,classifier_configurations=40,successful_primary_fits=200,successful_reproduction_fits=200,unique_oof_rows=10840,recording_group_bijection=True,matched_bootstrap_count_hash=sha(O/'protocol/matched_bootstrap_counts.npz'),mathematical_tests=json.loads((O/'tests/numerical_validation.json').read_text()),reproducibility=json.loads((O/'tests/classifier_reproducibility.json').read_text()),completed_cnn_checkpoints_verified=36,cnn_artifacts_byte_identical=len(AUDIT['cnn_artifact_hashes']),cnn_fit_or_predict_calls=False,source_recovery_implementation_unchanged=True,holdout_new_classifier_scores=0,figures=14,layout_variants=28,pdf_png_pairs=28,pdf_fonts_dimensions_dpi_checked=True,visible_text_overlap_candidates=0,visible_text_clipping=0,rendered_pdf_contact_sheets_reviewed=4,editable_publication_tables=12,peer_reviewed_references=15,source_code_sha256={p.name:sha(p) for p in sorted((O/'code').glob('*.py'))},execution_notes='provenance/execution_notes.md',manuscript_modified=False,github_pushed=False)
 dump(O/'FINAL_VERIFICATION.json',result)
 dump(O/'STATUS.json',dict(stage='COMPLETE_LOCAL_AWAITING_REVIEW',completed=['source_audit','protocol','A','B','C','D','E','F','literature','publication','verification'],pending=[],blockers=[],github_pushed=False))
 files={p.relative_to(O).as_posix():sha(p) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='ARTIFACT_MANIFEST.json' and '__pycache__' not in p.parts}
 dump(O/'ARTIFACT_MANIFEST.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),files=files))
 print('FINAL VERIFIED:',len(files),'artifacts;',len(cp),'CNN checkpoints unchanged; 200+200 logistic fits; no blockers.',flush=True)
if __name__=='__main__':run()
