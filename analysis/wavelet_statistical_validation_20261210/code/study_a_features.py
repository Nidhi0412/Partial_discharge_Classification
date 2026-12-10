"""Study A: exact preparation verification and development-only wavelet features."""
from common import *
import pywt
from scipy.signal import resample_poly
from prepare_waveform_grouped_recovery import read_capture
from signal_pipeline import common_sample

def features(x,w):
 wave=pywt.Wavelet(w);assert pywt.dwt_max_level(len(x),wave.dec_len)>=5
 coeff=pywt.wavedec(x,w,mode='symmetric',level=5)
 e=np.array([np.dot(coeff[-j],coeff[-j]) for j in range(1,6)]);total=e.sum()
 if total<=0 or np.any(e<=0) or not np.isfinite(e).all():raise ValueError('Undefined energy/log feature')
 p=e/total;h=-np.sum(p[p>0]*np.log2(p[p>0]));assert np.isclose(p.sum(),1) and 0<=h<=np.log2(5)
 return dict(total_energy=float(total),log10_total_energy=float(np.log10(total)),entropy=float(h),**{f'E_D{j}':float(e[j-1]) for j in range(1,6)},**{f'log10_E_D{j}':float(np.log10(e[j-1])) for j in range(1,6)},**{f'p_D{j}':float(p[j-1]) for j in range(1,6)})
def run():
 guard();config=json.loads((PREP/'preprocessing_config.json').read_text())['common_grid'];rows=[];verification=[];regimes=[];arrays={}
 historical={a:{(r['source'],r['wavelet']):r for r in read(ROOT/('analysis/waveform_factorial/'+('common_grid/' if a=='A1' else '')+'recording_features.csv'))} for a in ['A0','A1']}
 for parent in PARENTS:
  t,x,dt=read_capture(RAW/parent['source']);x[x==0]=0
  assert hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()==parent['recording_id']
  timeline,a2,meta=common_sample(t,x,config);digest=hashlib.sha256(a2.astype('<f8').tobytes()).hexdigest();assert digest==parent['group_id']
  verification.append(dict(recording_id=parent['recording_id'],source=parent['source'],partition=parent['partition'],samples=len(a2),common_grid_sha256=digest,source_sha256=sha(RAW/parent['source']),matches=True))
  if parent['partition']!='development':continue
  a1=resample_poly(x,up=1,down=2,padtype='line') if int(parent['downsample_factor'])==2 else x.copy();start=(len(a1)-5000)//2;a1=a1[start:start+5000]
  for regime,signal,step in [('A0',x,dt),('A1',a1,8e-10),('A2',a2,8e-10)]:
   arrays[regime+'_'+parent['recording_id']]=signal
   regimes.append(dict(recording_id=parent['recording_id'],source=parent['source'],cell=parent['cell'],regime=regime,samples=len(signal),dt_seconds=step,baseline_correction='median fixed physical baseline' if regime=='A2' else 'none'))
   for w in WAVES:
    f=features(signal,w)
    if regime in historical:
     old=historical[regime][parent['source'],w];assert old['cell']==parent['cell']
     for name,value in [('detail_energy',f['total_energy']),('entropy',f['entropy'])]+[(f'D{j}_energy',f[f'E_D{j}']) for j in range(1,6)]:np.testing.assert_allclose(value,float(old[name]),rtol=1e-12,atol=1e-14)
    rows.append(dict(regime=regime,recording_id=parent['recording_id'],group_id=parent['group_id'],source=parent['source'],cell=parent['cell'],material=parent['material'],electrode=parent['electrode'],validation_fold=parent['validation_fold'],wavelet=w,**f))
 assert len(rows)==271*4*3 and len(verification)==338
 write(O/'features/recording_features_all_regimes.csv',rows);write(O/'features/recording_features_cnn_aligned.csv',[r for r in rows if r['regime']=='A2'])
 write(O/'features/preprocessing_regime_comparison.csv',regimes);write(O/'features/waveform_preprocessing_verification.csv',verification)
 np.savez_compressed(O/'features/development_waveforms.npz',**arrays)
 props=[dict(wavelet=w,filter_length=pywt.Wavelet(w).dec_len,support_length=pywt.Wavelet(w).dec_len-1,vanishing_moments=pywt.Wavelet(w).vanishing_moments_psi,max_level_A2=pywt.dwt_max_level(4375,pywt.Wavelet(w).dec_len),boundary='symmetric') for w in WAVES]
 write(O/'wavelet_sensitivity/wavelet_properties.csv',props)
 (O/'features/preprocessing_alignment_report.md').write_text('# Preprocessing alignment\n\nAll 338 common-grid hashes match the frozen CNN preparation. New features use only the 271 development parents. A0 native-grid and A1 polyphase/middle-5000 features exactly reproduce the historical saved values for these same identities. A2 uses the original physical-window FIR/median preparation and 4375 samples. These are paired transformations of the same observations, not independent cohorts. Whole-cohort historical estimates are preserved, not pooled into development inference.\n')
 counts();state('A_COMPLETE')
if __name__=='__main__':run()
