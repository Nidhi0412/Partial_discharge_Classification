"""Study E: unchanged preprocessing and acquisition diagnostics."""
from common import *
import pywt
from scipy.signal import freqz,group_delay
from scipy.stats import spearmanr
from prepare_waveform_grouped_recovery import read_capture
from signal_pipeline import common_sample,anti_alias_coefficients,mask
from wavelet_pipeline import transform
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from study_d_classification import metrics

def run():
 guard();pre=json.loads((PREP/'preprocessing_config.json').read_text());config=pre['common_grid'];ic=pre['image'];taps=anti_alias_coefficients(config)
 assert len(taps)==81 and np.allclose(taps,taps[::-1]);fs=2.5e9
 freq,h=freqz(taps,worN=8192,fs=fs);phase=np.unwrap(np.angle(h));response=[dict(frequency_hz=float(f),magnitude=float(abs(z)),magnitude_db=float(20*np.log10(max(abs(z),np.finfo(float).tiny))),unwrapped_phase_rad=float(ph),group_delay_samples=40.) for f,z,ph in zip(freq,h,phase)]
 write(O/'technical_verification/fir_response.csv',response);write(O/'technical_verification/fir_coefficients.csv',[dict(tap=i,value=float(v)) for i,v in enumerate(taps)])
 window=[];base=[];coverage=[];arrays=np.load(O/'features/development_waveforms.npz');image={r['image_id']:r for r in read(PREP/'image_provenance_manifest.csv')};parents={r['recording_id']:r for r in DEV}
 for i,p in enumerate(DEV):
  key=p['recording_id'];t,x,dt=read_capture(RAW/p['source']);timeline,y,meta=common_sample(t,x,config);np.testing.assert_array_equal(y,arrays['A2_'+key]);bm=mask(timeline,config['baseline_window_s']);assert bm.sum()==625
  raw_baseline=(t>=-1e-6)&(t<-.5e-6);assert raw_baseline.sum()>=625
  centered=x-meta['baseline_offset_removed_v'];first=meta['source_first_index'];stop=first+4375*meta['downsample_factor'];assert stop<=len(x)
  retained=float(np.dot(centered[first:stop],centered[first:stop])*dt/(np.dot(centered,centered)*dt));assert 0<=retained<=1+1e-12
  peak=int(np.argmax(np.abs(centered)));a2peak=float(np.max(np.abs(y)));edge=max(float(np.max(np.abs(y[:219]))),float(np.max(np.abs(y[-219:]))));rms=float(np.sqrt(np.mean(y*y)));brms=float(np.sqrt(np.mean(y[bm]**2)))
  window.append(dict(recording_id=key,cell=p['cell'],target_samples=len(y),source_samples=len(x),source_dt_s=dt,window_start_s=timeline[0],window_last_s=timeline[-1],analysis_end_exclusive_s=2e-6,baseline_samples=int(bm.sum()),left_real_context=meta['left_filter_context_samples'],right_real_context=meta['right_filter_context_samples'],source_peak_time_s=float(t[peak]),source_peak_outside_window=not(-1.5e-6<=t[peak]<2e-6),retained_native_baseline_centered_squared_amplitude_integral=retained,edge_peak_fraction=edge/a2peak,boundary_flag=edge/a2peak>=.5,baseline_rms_fraction=brms/rms,baseline_flag=brms/rms>=.5))
  base.append(dict(recording_id=key,cell=p['cell'],source_baseline_samples=int(raw_baseline.sum()),source_baseline_median=float(np.median(x[raw_baseline])),source_baseline_rms=float(np.sqrt(np.mean(x[raw_baseline]**2))),source_baseline_peak=float(np.max(np.abs(x[raw_baseline]))),removed_median=meta['baseline_offset_removed_v'],A2_centered_baseline_median=float(np.median(y[bm])),A2_centered_baseline_rms=brms,A2_centered_baseline_peak=float(np.max(np.abs(y[bm])))))
  for j in range(1,6):
   normalized,detail,info=transform(y,8e-10,'db2',j,ic);r=image[key+'_D'+str(j)]
   np.testing.assert_allclose([info['normalization_min'],info['normalization_max']],[float(r['normalization_min']),float(r['normalization_max'])],rtol=1e-12,atol=1e-15)
   assert info['detail_dt_seconds']==float(r['cwt_input_dt_seconds'])
   for scale,f in zip(info['scales'],info['cwt_row_frequency_hz']):coverage.append(dict(recording_id=key,detail=j,coefficient_samples=len(detail),effective_dt_s=info['detail_dt_seconds'],scale=scale,nominal_coefficient_frequency_hz=f,normalization_min=info['normalization_min'],normalization_max=info['normalization_max'],boundary_note='finite DWT sequence and Morlet support; not original RF calibration'))
  if (i+1)%50==0:print('CWT metadata verified',i+1,flush=True)
 write(O/'technical_verification/waveform_window_diagnostics.csv',window);write(O/'technical_verification/baseline_diagnostics.csv',base);write(O/'technical_verification/cwt_scale_coverage.csv',coverage)
 recovery=PREP.parent/'recovery';im=read(recovery/'image_manifest.csv');render={r['recording_id']:float(r['normalization_max']) for r in im if r['representation']=='C'}
 # Original shortcut definition includes a direct-CWT rendering bound, not a D1-D5 maximum.
 designs={'acquisition_only':np.array([[float(p['dt_seconds'])*1e9,float(p['source_start_s'])*1e6] for p in DEV]),'baseline_only':np.array([[float(p['baseline_offset_removed_v']),float(p['baseline_rms'])] for p in DEV]),'rendering_bound_only':np.array([[render[p['recording_id']]] for p in DEV])}
 scores=[];expected=json.loads((PREP/'shortcut_screen.json').read_text())['development_oof_balanced_accuracy']
 for name,x in designs.items():
  pred=np.empty(271,int)
  for fold in range(1,6):
   tr=FOLDS!=fold;model=make_pipeline(StandardScaler(),LogisticRegression()).fit(x[tr],YM[tr]);pred[~tr]=model.predict(x[~tr])
  score=float(balanced_accuracy_score(YM,pred));np.testing.assert_allclose(score,expected[name],atol=1e-14)
  scores.append(dict(diagnostic=name,balanced_accuracy=score,features={'acquisition_only':'native dt (ns), source start time (us)','baseline_only':'removed A2 median, stored centered A2 RMS under original timeline comparison mask','rendering_bound_only':'single maximum of direct morl CWT magnitude (representation C), before image normalization'}[name],reproduced=True))
 write(O/'technical_verification/acquisition_shortcut_diagnostics.csv',scores)
 meta=[]
 for cell in CELLS:
  subset=[p for p in DEV if p['cell']==cell]
  meta.append(dict(cell=cell,n=len(subset),dt_ns_min=min(float(p['dt_seconds'])*1e9 for p in subset),dt_ns_max=max(float(p['dt_seconds'])*1e9 for p in subset),source_start_us_min=min(float(p['source_start_s'])*1e6 for p in subset),source_start_us_max=max(float(p['source_start_s'])*1e6 for p in subset)))
 write(O/'technical_verification/acquisition_metadata_summary.csv',meta)
 support=[]
 for electrode in ['All','Pointed','Flat']:
  cells=[r for r in DEV if electrode=='All' or r['electrode']==electrode]
  a=np.array([float(r['source_start_s']) for r in cells if r['material']=='Nomex']);b=np.array([float(r['source_start_s']) for r in cells if r['material']=='Teflon']);low=max(a.min(),b.min());high=min(a.max(),b.max())
  support.append(dict(electrode=electrode,start_time_overlap_exists=bool(low<=high),overlap_lower_s=low,overlap_upper_s=high,adjustment='not performed; observational acquisition overlap does not establish identifiability'))
 write(O/'technical_verification/acquisition_common_support.csv',support)
 subgroup=[]
 for model in ['small_cnn','mobilenetv3_small_frozen','mobilenetv3_small_finetuned','vgg16','resnet50_corrected']:
  rr={r['recording_id']:r for r in read(CNN/f'predictions/waveform_level/{model}_development_oof.csv')}
  for name,indices in [('flat',np.where(np.array([p['electrode']=='Flat' for p in DEV]))[0]),('pointed',np.where(np.array([p['electrode']=='Pointed' for p in DEV]))[0]),('native_0.8ns',np.where(np.array([np.isclose(float(p['dt_seconds']),8e-10,rtol=0,atol=1e-15) for p in DEV]))[0])]:
   p=np.array([float(rr[IDS[i]]['p_teflon']) for i in indices]);subgroup.append(dict(model=model,subgroup=name,n=len(indices),**metrics(YM[indices],p)))
 write(O/'technical_verification/cnn_acquisition_subgroup_metrics.csv',subgroup)
 # Exact Nyquist cutoff is half amplitude (-6 dB), not a measured passband specification.
 f,z=freqz(taps,worN=np.array([.25e9,.5e9,.625e9,.75e9,1e9]),fs=fs)
 dump(O/'technical_verification/filter_summary.json',dict(length=81,kaiser_beta=8.6,source_fs_hz=fs,target_fs_hz=1.25e9,cutoff_hz=.625e9,cutoff_definition='firwin cutoff=0.5 normalized to source Nyquist; half amplitude',linear_phase_delay_samples=40,delay_ns=16,implementation='resample_poly centers FIR and crops verified real context; not uncompensated 16 ns shift',measured_db={str(float(f)):float(20*np.log10(abs(v))) for f,v in zip(f,z)},invented_ripple_or_attenuation_specifications=False))
 state('E_COMPLETE')
if __name__=='__main__':run()
