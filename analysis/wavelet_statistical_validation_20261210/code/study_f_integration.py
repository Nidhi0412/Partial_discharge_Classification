"""Study F: descriptor and existing CNN OOF joins; no CNN calls."""
from common import *
from scipy.stats import spearmanr
from study_d_classification import metrics

def run():
 guard();features=read(O/'features/recording_features_cnn_aligned.csv');by={(r['recording_id'],r['wavelet']):r for r in features};integrated=[];single=[];relationships=[]
 contrasts=read(O/'factorial/factorial_contrasts.csv');details=[]
 for model in ['small_cnn','mobilenetv3_small_frozen','mobilenetv3_small_finetuned','vgg16','resnet50_corrected']:
  wr={r['recording_id']:r for r in read(CNN/f'predictions/waveform_level/{model}_development_oof.csv')};im=read(CNN/f'predictions/image_level/{model}_development_oof.csv');lookup={(r['recording_id'],int(r['true_dwt_level'])):r for r in im};assert set(wr)==set(IDS)
  for i,k in enumerate(IDS):
   probs=[float(lookup[k,j]['p_teflon']) for j in range(1,6)];mean=float(np.mean(probs));np.testing.assert_allclose(mean,float(wr[k]['p_teflon']),rtol=1e-12,atol=1e-15)
   assert all(int(lookup[k,j]['fold'])==FOLDS[i] for j in range(1,6))
   for wave in WAVES:
    f=by[k,wave];integrated.append(dict(model=model,recording_id=k,group_id=DEV[i]['group_id'],fold=int(FOLDS[i]),material=DEV[i]['material'],electrode=DEV[i]['electrode'],wavelet=wave,total_energy=f['total_energy'],log10_total_energy=f['log10_total_energy'],entropy=f['entropy'],**{f'E_D{j}':f[f'E_D{j}'] for j in range(1,6)},**{f'p_D{j}':f[f'p_D{j}'] for j in range(1,6)},**{f'cnn_probability_D{j}':probs[j-1] for j in range(1,6)},cnn_aggregate=mean,cnn_correct=int((mean>=.5)==YM[i]),cnn_confidence=max(mean,1-mean)))
  agg=np.array([float(wr[k]['p_teflon']) for k in IDS]);aggregate=metrics(YM,agg)
  for j in range(1,6):
   p=np.array([float(lookup[k,j]['p_teflon']) for k in IDS]);m=metrics(YM,p)
   single.append(dict(model=model,detail=j,**m,aggregation_accuracy=aggregate['accuracy'],aggregation_balanced_accuracy=aggregate['balanced_accuracy'],detail_minus_aggregation_balanced_accuracy=m['balanced_accuracy']-aggregate['balanced_accuracy'],detail_better_than_aggregation=m['balanced_accuracy']>aggregate['balanced_accuracy']))
   for wave in WAVES:
    f=f'log10_E_D{j}';contrast=next(r for r in contrasts if r['regime']=='A2' and r['wavelet']==wave and r['descriptor']==f and r['contrast']=='material')
    values=np.array([float(by[k,wave][f'E_D{j}']) for k in IDS]);details.append(dict(model=model,wavelet=wave,detail=j,mean_energy=float(values.mean()),material_log_energy_contrast=float(contrast['estimate']),detail_balanced_accuracy=m['balanced_accuracy'],detail_roc_auc=m['roc_auc']))
  for wave in WAVES:
   for descriptor in ['log10_total_energy','entropy']+[f'p_D{j}' for j in range(1,6)]:
    values=np.array([float(by[k,wave][descriptor]) for k in IDS]);rho=spearmanr(values,agg).statistic
    relationships.append(dict(model=model,wavelet=wave,descriptor=descriptor,spearman_with_probability=float(rho),n=271,interpretation='descriptive association; mixes labels and acquisition; not CNN attribution'))
 write(O/'integrated_analysis/integrated_waveform_analysis.csv',integrated);write(O/'integrated_analysis/detail_energy_predictive_comparison.csv',details);write(O/'integrated_analysis/single_detail_vs_aggregation.csv',single);write(O/'integrated_analysis/descriptor_probability_relationships.csv',relationships)
 rankings=[]
 for wave in WAVES:
  data=[r for r in details if r['model']=='vgg16' and r['wavelet']==wave];energy=max(data,key=lambda r:r['mean_energy']);contrast=max(data,key=lambda r:abs(r['material_log_energy_contrast']))
  rankings.append(dict(wavelet=wave,largest_mean_energy_detail=energy['detail'],largest_absolute_material_log_energy_contrast_detail=contrast['detail'],same_level=energy['detail']==contrast['detail']))
 write(O/'wavelet_sensitivity/energy_contrast_level_comparison.csv',rankings)
 state('F_COMPLETE')
if __name__=='__main__':run()
