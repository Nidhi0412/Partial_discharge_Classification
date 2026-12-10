"""Study D: exactly 200 fixed logistic fits; saved CNN predictions only."""
from common import *
import warnings
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,recall_score,roc_auc_score,brier_score_loss,confusion_matrix

def metrics(y,p):
 pred=p>=.5;cm=confusion_matrix(y,pred,labels=[0,1]);rc=recall_score(y,pred,labels=[0,1],average=None)
 return dict(accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro')),recall_0=float(rc[0]),recall_1=float(rc[1]),roc_auc=float(roc_auc_score(y,p)),brier=float(brier_score_loss(y,p)),tn=int(cm[0,0]),fp=int(cm[0,1]),fn=int(cm[1,0]),tp=int(cm[1,1]))
def bootstrap_scores(y,p,w):
 correct=((p>=.5)==y).astype(float)
 return dict(accuracy=(w@correct)/w.sum(axis=1),balanced_accuracy=.5*((w@(correct*(1-y)))/(w@(1-y))+(w@(correct*y))/(w@y)))
def run(output=None):
 guard();output=output or O/'descriptor_classification';output.mkdir(exist_ok=True)
 features=read(O/'features/recording_features_cnn_aligned.csv');foldrows=[];pooled=[];preds=[];fits=[];savep={};boot=counts();bs={}
 for wave in WAVES:
  lookup={r['recording_id']:r for r in features if r['wavelet']==wave}
  for name,cols in CFG['classifier']['features'].items():
   x=np.array([[float(lookup[k][f]) for f in cols] for k in IDS]);assert np.isfinite(x).all()
   for target,y in [('material',YM),('electrode',YG)]:
    p=np.full(271,np.nan);seen=np.zeros(271,dtype=int)
    for fold in range(1,6):
     train=FOLDS!=fold;val=~train;assert not set(np.array(IDS)[train])&set(np.array(IDS)[val]);assert all(DEV[i]['partition']=='development' for i in np.flatnonzero(train|val))
     model=Pipeline([('scale',StandardScaler()),('logit',LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,fit_intercept=True,class_weight=None))])
     with warnings.catch_warnings():
      warnings.simplefilter('error',ConvergenceWarning);model.fit(x[train],y[train])
     np.testing.assert_allclose(model['scale'].mean_,x[train].mean(axis=0),rtol=1e-12,atol=1e-12)
     p[val]=model.predict_proba(x[val])[:,1];seen[val]+=1
     foldrows.append(dict(wavelet=wave,features=name,target=target,fold=fold,n_train=int(train.sum()),n_validation=int(val.sum()),**metrics(y[val],p[val])))
     fits.append(dict(wavelet=wave,features=name,target=target,fold=fold,train_ids_sha256=hashlib.sha256(''.join(np.array(IDS)[train]).encode()).hexdigest(),validation_ids_sha256=hashlib.sha256(''.join(np.array(IDS)[val]).encode()).hexdigest(),scaler_means=json.dumps(model['scale'].mean_.tolist()),scaler_scales=json.dumps(model['scale'].scale_.tolist()),coefficients=json.dumps(model['logit'].coef_.tolist()),intercept=json.dumps(model['logit'].intercept_.tolist()),iterations=int(model['logit'].n_iter_[0])))
    assert np.all(seen==1) and np.isfinite(p).all();savep[wave,name,target]=p;bs[wave,name,target]=bootstrap_scores(y,p,boot)
    pooled.append(dict(wavelet=wave,features=name,target=target,n=271,**metrics(y,p)))
    preds.extend(dict(wavelet=wave,features=name,target=target,recording_id=k,group_id=DEV[i]['group_id'],cell=DEV[i]['cell'],fold=int(FOLDS[i]),y_true=int(y[i]),probability=float(p[i]),y_pred=int(p[i]>=.5)) for i,k in enumerate(IDS))
 assert len(fits)==200 and len(preds)==10840
 summary=[]
 for r in pooled:
  selected=[x for x in foldrows if all(x[k]==r[k] for k in ['wavelet','features','target'])];new={k:r[k] for k in ['wavelet','features','target']}
  for key in metrics(YM,savep['db2','F5','material']):
   v=[x[key] for x in selected];new[key+'_mean']=float(np.mean(v));new[key+'_sample_sd']=float(np.std(v,ddof=1))
  summary.append(new)
 material_electrode=[]
 for wave in WAVES:
  for name in CFG['classifier']['features']:
   mat=metrics(YM,savep[wave,name,'material']);geo=metrics(YG,savep[wave,name,'electrode']);diff=bs[wave,name,'material']['balanced_accuracy']-bs[wave,name,'electrode']['balanced_accuracy'];lo,hi=bounds(diff)
   material_electrode.append(dict(wavelet=wave,features=name,material_balanced_accuracy=mat['balanced_accuracy'],electrode_balanced_accuracy=geo['balanced_accuracy'],difference=mat['balanced_accuracy']-geo['balanced_accuracy'],lower_95=lo,upper_95=hi,interpretation='conditional matched cell-stratified saved-OOF bootstrap; targets differ; not McNemar'))
 comparisons=[];baseline=savep['db2','F5','material'];basepoint=metrics(YM,baseline)
 for model in ['small_cnn','mobilenetv3_small_frozen','mobilenetv3_small_finetuned','vgg16','resnet50_corrected']:
  rr={r['recording_id']:r for r in read(CNN/f'predictions/waveform_level/{model}_development_oof.csv')};assert set(rr)==set(IDS)
  assert all(int(rr[k]['fold'])==FOLDS[i] and int(rr[k]['y_true'])==YM[i] for i,k in enumerate(IDS))
  p=np.array([float(rr[k]['p_teflon']) for k in IDS]);m=metrics(YM,p);scores=bootstrap_scores(YM,p,boot);record=dict(cnn=model,baseline='db2_F5_material')
  for key in ['accuracy','balanced_accuracy']:
   diff=scores[key]-bs['db2','F5','material'][key];lo,hi=bounds(diff);record.update({key+'_cnn':m[key],key+'_baseline':basepoint[key],key+'_difference':m[key]-basepoint[key],key+'_difference_lower_95':lo,key+'_difference_upper_95':hi})
  record.update(roc_auc_cnn=m['roc_auc'],roc_auc_baseline=basepoint['roc_auc'],interpretation='Exploratory post-CNN matched comparison; CNN checkpoint choice used validation; no hypothesis test')
  comparisons.append(record)
 for name,rows in [('descriptor_oof_predictions',preds),('descriptor_fold_metrics',foldrows),('descriptor_pooled_metrics',pooled),('descriptor_fold_mean_sd',summary),('fit_provenance',fits),('material_vs_electrode_separability',material_electrode),('descriptor_vs_cnn_comparison',comparisons)]:write(output/(name+'.csv'),rows)
 dump(output/'classifier_configurations.json',CFG['classifier'])
 if output==O/'descriptor_classification':state('D_COMPLETE')
 print('Fits:',len(fits),'db2 F5:',basepoint,flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path);args=p.parse_args();run(args.out)
