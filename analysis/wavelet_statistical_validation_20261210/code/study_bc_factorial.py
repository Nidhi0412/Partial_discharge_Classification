"""Studies B/C: fixed factorial contrasts and multiscale sensitivity."""
from common import *
from scipy.stats import t
CONTRASTS={'material':[-.5,-.5,.5,.5],'electrode':[.5,-.5,.5,-.5],'interaction':[-1,1,1,-1],'material_pointed':[-1,0,1,0],'material_flat':[0,-1,0,1],'electrode_nomex':[1,-1,0,0],'electrode_teflon':[0,0,1,-1]}
FEATURES=['log10_total_energy','entropy']+[f'log10_E_D{j}' for j in range(1,6)]+[f'p_D{j}' for j in range(1,6)]
def welch(means,var,n,w,alpha=.05):
 w=np.array(w);a=w*w*var/n;se=float(np.sqrt(a.sum()));df=float(a.sum()**2/(a*a/(n-1)).sum());est=float(w@means);margin=float(t.ppf(1-alpha/2,df)*se)
 return dict(estimate=est,se=se,df=df,lower=est-margin,upper=est+margin,p_raw=float(2*t.sf(abs(est/se),df)))
def holm(rows):
 previous=0
 for rank,r in enumerate(sorted(rows,key=lambda r:r['p_raw'])):
  previous=max(previous,min(1.,(len(rows)-rank)*r['p_raw']));r['p_holm']=previous

def run():
 guard();data=read(O/'features/recording_features_all_regimes.csv');boot=counts();desc=[];contr=[];magnitude=[];diags=[];components=[];boot_saved={};sizes=np.array([sum(CELL==c) for c in CELLS])
 for regime in ['A0','A1','A2']:
  family=[]
  for wave in WAVES:
   lookup={r['recording_id']:r for r in data if r['regime']==regime and r['wavelet']==wave};assert set(lookup)==set(IDS)
   x=np.array([[float(lookup[k][f]) for f in FEATURES] for k in IDS]);means=np.array([x[CELL==c].mean(axis=0) for c in CELLS]);var=np.array([x[CELL==c].var(axis=0,ddof=1) for c in CELLS])
   bmeans=np.stack([boot[:,CELL==c]@x[CELL==c]/sizes[i] for i,c in enumerate(CELLS)],axis=1)
   for j,f in enumerate(FEATURES):
    for i,cell in enumerate(CELLS):
     v=x[CELL==cell,j];desc.append(dict(regime=regime,wavelet=wave,descriptor=f,cell=cell,n=len(v),mean=float(v.mean()),sd=float(v.std(ddof=1)),median=float(np.median(v)),q1=float(np.quantile(v,.25)),q3=float(np.quantile(v,.75))))
    results={}
    for name,w in CONTRASTS.items():
     r=welch(means[:,j],var[:,j],sizes,w);results[name]=r
     record=dict(regime=regime,wavelet=wave,descriptor=f,contrast=name,**r,energy_ratio=10**r['estimate'] if f.startswith('log10') else '')
     contr.append(record);family.append(record)
    bm=bmeans[:,:,j]@np.array(CONTRASTS['material']);bg=bmeans[:,:,j]@np.array(CONTRASTS['electrode']);bd=np.abs(bm)-np.abs(bg);lo,hi=bounds(bd)
    m=results['material']['estimate'];g=results['electrode']['estimate'];inter=results['interaction']['estimate'];magnitude.append(dict(regime=regime,wavelet=wave,descriptor=f,material=m,electrode=g,interaction=inter,D=abs(m)-abs(g),D_lower_95=lo,D_upper_95=hi,bootstrap_draws=10000,interval='descriptive cell-stratified matched percentile; nonregular at zero'))
    boot_saved[f'{regime}_{wave}_{f}_material']=bm;boot_saved[f'{regime}_{wave}_{f}_electrode']=bg
    if regime=='A2' and f in FEATURES[:2]:
     parts=np.array([m*m,g*g,inter*inter/4]);np.testing.assert_allclose(parts.sum(),np.sum((means[:,j]-means[:,j].mean())**2),rtol=1e-12)
     for name,value in zip(['material','electrode','interaction'],parts):components.append(dict(wavelet=wave,descriptor=f,component=name,between_cell_ss=float(value),relative_contribution=float(value/parts.sum()),interpretation='share of equally weighted between-cell mean variation only'))
    if regime=='A2':
     fam,n=(('primary_A2_db2',4) if wave=='db2' else ('secondary_A2_other_wavelet',12)) if f in FEATURES[:2] else (('secondary_A2_detail_log_energy',40) if f.startswith('log10') else ('secondary_A2_relative_energy',40))
    elif f in FEATURES[:2]:fam,n='exploratory_'+regime,16
    else:continue
    for name,w in [('M_minus_G',[-1,0,0,1]),('M_plus_G',[0,-1,1,0])]:
     r=welch(means[:,j],var[:,j],sizes,w,alpha=.05/n);diags.append(dict(regime=regime,wavelet=wave,descriptor=f,diagonal=name,family=fam,family_size=n,**r))
  assert len(family)==336;holm(family)
 for r in magnitude:
  group=[d for d in diags if all(d[k]==r[k] for k in ['regime','wavelet','descriptor'])]
  r['dominance_established']=len(group)==2 and (all(d['lower']>0 for d in group) or all(d['upper']<0 for d in group))
 write(O/'factorial/factorial_descriptive_statistics.csv',desc);write(O/'factorial/factorial_contrasts.csv',contr);write(O/'factorial/contrast_magnitude_comparison.csv',magnitude);write(O/'factorial/simultaneous_diagonal_contrasts.csv',diags);write(O/'factorial/between_cell_variation_components.csv',components)
 np.savez_compressed(O/'factorial/matched_contrast_bootstrap.npz',**boot_saved)
 # Matched preprocessing and wavelet sensitivity use the already fixed draws.
 sensitivity=[]
 for f in FEATURES[:2]:
  for wave in WAVES:
   for a,b in [('A0','A1'),('A0','A2'),('A1','A2')]:
    diff=boot_saved[f'{b}_{wave}_{f}_material']-boot_saved[f'{a}_{wave}_{f}_material'];lo,hi=bounds(diff)
    sensitivity.append(dict(comparison='preprocessing',descriptor=f,wavelet=wave,reference=a,alternative=b,material_contrast_change=next(r['estimate'] for r in contr if r['regime']==b and r['wavelet']==wave and r['descriptor']==f and r['contrast']=='material')-next(r['estimate'] for r in contr if r['regime']==a and r['wavelet']==wave and r['descriptor']==f and r['contrast']=='material'),lower_95=lo,upper_95=hi))
  for a,b in __import__('itertools').combinations(WAVES,2):
   diff=boot_saved[f'A2_{b}_{f}_material']-boot_saved[f'A2_{a}_{f}_material'];lo,hi=bounds(diff)
   sensitivity.append(dict(comparison='wavelet',descriptor=f,wavelet='A2',reference=a,alternative=b,material_contrast_change=next(r['estimate'] for r in contr if r['regime']=='A2' and r['wavelet']==b and r['descriptor']==f and r['contrast']=='material')-next(r['estimate'] for r in contr if r['regime']=='A2' and r['wavelet']==a and r['descriptor']==f and r['contrast']=='material'),lower_95=lo,upper_95=hi))
 write(O/'wavelet_sensitivity/paired_sensitivity.csv',sensitivity)
 write(O/'wavelet_sensitivity/wavelet_sensitivity_contrasts.csv',[r for r in contr if r['regime']=='A2'])
 for kind,prefix in [('absolute','E_D'),('relative','p_D')]:
  write(O/f'wavelet_sensitivity/detail_level_{kind}_energy.csv',[dict(recording_id=r['recording_id'],wavelet=r['wavelet'],cell=r['cell'],detail=j,value=r[prefix+str(j)]) for r in data if r['regime']=='A2' for j in range(1,6)])
 state('B_COMPLETE');state('C_COMPLETE')
 print('Primary dominance:',[r for r in magnitude if r['regime']=='A2' and r['wavelet']=='db2' and r['descriptor'] in FEATURES[:2]],flush=True)
if __name__=='__main__':run()
