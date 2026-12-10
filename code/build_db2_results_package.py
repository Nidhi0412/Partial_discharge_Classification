"""Audit completed fits and derive a new results package without fitting or scoring models."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import html
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, precision_recall_curve, precision_recall_fscore_support,
    roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'small_cnn':'Small CNN', 'mobilenetv3_small_frozen':'MobileNet frozen',
          'mobilenetv3_small_finetuned':'MobileNet fine-tuned', 'vgg16':'VGG16',
          'resnet50_corrected':'Corrected ResNet50', 'resnet50_head':'ResNet50 head'}
COLORS = ['#4c566a','#0072b2','#009e73','#e69f00','#cc79a7']
HASH_CACHE = {}


def digest(path):
    path=Path(path);stat=path.stat();key=(str(path.resolve()),stat.st_size,stat.st_mtime_ns)
    if key not in HASH_CACHE:
        with path.open('rb') as stream:HASH_CACHE[key]=hashlib.file_digest(stream, 'sha256').hexdigest()
    return HASH_CACHE[key]


def read(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def clean(value):
    if isinstance(value, dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value): return None
    if isinstance(value, Path): return str(value)
    return value


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(clean(value), stream, indent=2, allow_nan=False);stream.write('\n')


def write(path, rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('x', newline='', encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:json.dumps(clean(v)) if isinstance(v,(list,dict)) else clean(v) for k,v in r.items()} for r in rows)


def calibration(y,p):
    confidence=np.maximum(p,1-p);correct=(p>=.5)==y;bins=[];ece=0.
    for low,high in zip(np.linspace(.5,1,11)[:-1],np.linspace(.5,1,11)[1:]):
        mask=(confidence>=low)&((confidence<=high) if high==1 else (confidence<high))
        if mask.any():
            acc=float(correct[mask].mean());conf=float(confidence[mask].mean())
            ece+=float(mask.mean())*abs(acc-conf)
            bins.append(dict(lower=low,upper=high,count=int(mask.sum()),accuracy=acc,confidence=conf))
    return ece,bins


def metrics(rows):
    y=np.array([int(r['y_true']) for r in rows]);p=np.array([float(r['p_teflon']) for r in rows]);pred=p>=.5
    cm=confusion_matrix(y,pred,labels=[0,1]);pr,rc,f1,support=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
    ece,bins=calibration(y,p)
    result=dict(samples=len(rows),waveforms=len({r['recording_id'] for r in rows}),
        accuracy=accuracy_score(y,pred),balanced_accuracy=float(rc.mean()),
        macro_precision=float(pr.mean()),macro_recall=float(rc.mean()),macro_f1=float(f1.mean()),
        weighted_f1=float(np.average(f1,weights=support)),sensitivity=float(rc[1]),specificity=float(rc[0]),
        roc_auc=roc_auc_score(y,p) if len(np.unique(y))==2 else None,
        average_precision=average_precision_score(y,p) if len(np.unique(y))==2 else None,
        brier=brier_score_loss(y,p),ece_10=ece,tn=int(cm[0,0]),fp=int(cm[0,1]),fn=int(cm[1,0]),tp=int(cm[1,1]))
    for i,label in enumerate(['Nomex','Teflon']):
        result.update({label+'_precision':pr[i],label+'_recall':rc[i],label+'_f1':f1[i],label+'_support':int(support[i])})
    if len(np.unique(y))<2:
        for key in ['balanced_accuracy','macro_precision','macro_recall','macro_f1']:result[key]=None
        if not support[0]:result['specificity']=None
        if not support[1]:result['sensitivity']=None
    return result,bins


def aggregate(rows):
    groups=defaultdict(list)
    for row in rows: groups[row['recording_id']].append(row)
    result=[]
    for key,group in sorted(groups.items()):
        assert sorted(int(r['true_dwt_level']) for r in group)==[1,2,3,4,5]
        assert len({r['fold'] for r in group})==len({r['y_true'] for r in group})==1
        first=group[0];p=float(np.mean([r['p_teflon'] for r in group]))
        new={k:first[k] for k in ['recording_id','group_id','material','electrode','cell','source','fold','y_true']}
        new.update(p_teflon=p,y_pred=int(p>=.5),image_count=5)
        for r in group:new['p_D'+str(r['true_dwt_level'])]=r['p_teflon']
        result.append(new)
    return result


def wilson(correct,n):
    z=1.959963984540054;p=correct/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,center-half),min(1,center+half)


def weighted_auc(y,p,weights):
    order=np.argsort(p,kind='stable');values=p[order]
    starts=np.r_[0,np.flatnonzero(np.diff(values))+1]
    pos=np.add.reduceat(weights[:,order]*y[order],starts,axis=1)
    neg=np.add.reduceat(weights[:,order]*(1-y[order]),starts,axis=1)
    numerator=(pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(axis=1)
    denominator=pos.sum(axis=1)*neg.sum(axis=1)
    return np.divide(numerator,denominator,out=np.full(len(weights),np.nan),where=denominator>0)


def bootstrap(all_rows,models,draws=5000):
    first=all_rows[models[0]];ids=sorted({r['recording_id'] for r in first});lookup={k:i for i,k in enumerate(ids)}
    rng=np.random.default_rng(42);counts=np.zeros((draws,len(ids)),dtype=np.int16)
    for i in range(draws):counts[i]=np.bincount(rng.integers(0,len(ids),len(ids)),minlength=len(ids))
    result={}
    for model in models:
        rows=sorted(all_rows[model],key=lambda r:(r['recording_id'],r.get('true_dwt_level',0)))
        y=np.array([int(r['y_true']) for r in rows]);p=np.array([float(r['p_teflon']) for r in rows]);ix=np.array([lookup[r['recording_id']] for r in rows])
        correct=((p>=.5)==y).astype(float);values={k:[] for k in ['accuracy','balanced_accuracy','roc_auc']}
        for start in range(0,draws,250):
            weights=counts[start:start+250,ix].astype(float)
            values['accuracy'].extend((weights@correct)/weights.sum(axis=1))
            n0=weights@(1-y);n1=weights@y
            recall0=np.divide(weights@(correct*(1-y)),n0,out=np.full(len(weights),np.nan),where=n0>0)
            recall1=np.divide(weights@(correct*y),n1,out=np.full(len(weights),np.nan),where=n1>0)
            values['balanced_accuracy'].extend((recall0+recall1)/2)
            values['roc_auc'].extend(weighted_auc(y,p,weights))
        # Independently check weighted AUC against explicit resampling for a few draws.
        for i in range(3):
            image_weights=counts[i,ix];indices=np.repeat(np.arange(len(y)),image_weights)
            if len(np.unique(y[indices]))==2:
                np.testing.assert_allclose(values['roc_auc'][i],roc_auc_score(y[indices],p[indices]),atol=1e-12)
        result[model]={k:np.array(v) for k,v in values.items()}
    return result


def interval(values):
    values=np.asarray(values);valid=values[np.isfinite(values)]
    return (float(np.quantile(valid,.025)),float(np.quantile(valid,.975)),len(values)-len(valid)) if len(valid) else (None,None,len(values))


def build(batch,out,analysis_only=False):
    out.mkdir(parents=True,exist_ok=False)
    for folder in ['tables','figures','statistics','calibration','provenance','predictions/image_level','predictions/waveform_level','manuscript_results_package']:
        (out/folder).mkdir(parents=True)
    os.environ['MPLCONFIGDIR']=str(out/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
    plan=json.loads((batch/'plan.json').read_text());prep=Path(plan['dataset_preparation']);storage=Path(plan['run_storage_root']);models=plan['primary_models']
    assert json.loads((batch/'queue_status.json').read_text())['completed_jobs']==17
    for name,value in plan['source_sha256'].items():assert digest(ROOT/'code'/name)==value,name
    for name,value in plan['dataset_sha256'].items():assert digest(prep/name)==value,name
    for name,value in json.loads((prep/'dataset_integrity.json').read_text())['file_sha256'].items():assert digest(prep/name)==value,name
    provenance={r['image_id']:r for r in read(prep/'image_provenance_manifest.csv')}
    split=read(plan['splits']);final=read(batch/'splits/final_fit_membership.csv')
    assert digest(batch/'splits/final_fit_membership.csv')==plan['final_fit_membership_sha256']
    all_data={scope:{level:{} for level in ['image','waveform']} for scope in ['development_oof','holdout']}
    stages=[];checkpoints=[];inputs={};fold_metrics=[];counts=[]
    for job in plan['jobs']:
        run=Path(job['run_dir']);status=run/('holdout_evaluation/status.json' if job['command']=='evaluate' else 'status.json')
        assert json.loads(status.read_text())['status']=='COMPLETE',job['id']
        logs=sorted((batch/'logs').glob(job['id']+'_*.log'))
        assert logs
        log=logs[-1];start=int(re.search(r'_(\d+)\.log$',log.name).group(1));end=status.stat().st_mtime
        text=log.read_text(encoding='utf-8',errors='replace');epoch_seconds=[float(x) for x in re.findall(r'\b\d+/\d+ - ([0-9.]+)s - ',text)]
        config=json.loads((run/'run_config.json').read_text());assert config['split_sha256']==plan['split_sha256']
        if job['command']=='cv':
            for fold in range(1,6):
                f=run/f'fold_{fold}';completed=json.loads((f/'completed.json').read_text())
                for name,value in completed.items():assert digest(f/name)==value
                state=json.loads((f/'recovery_state.json').read_text())
                cfg=json.loads((f/'fold_config.json').read_text());assert cfg['seed']==42+fold
                for part in ['train','validation']:
                    members=read(f/f'effective_{part}.csv');expected={r['image_id'] for r in split if r['fold']==str(fold) and r['partition']==part}
                    assert {r['image_id'] for r in members}==expected
                    assert all(provenance[r['image_id']]['partition']=='development' for r in members)
                assert digest(f/'best.keras')==digest(f/state['best_file'])
                checkpoints.append(dict(model=job['model'],stage='cv',fold=fold,epochs=state['completed_epochs'],selected_epoch=int(re.search(r'(\d+)',state['best_file']).group(1)),best_val_loss=state['best_loss'],checkpoint_sha256=digest(f/'best.keras')))
        elif job['command']=='final-fit':
            state=json.loads((run/'recovery_state.json').read_text())
            for part in ['train','validation']:
                assert {r['image_id'] for r in read(run/f'effective_{part}.csv')}=={r['image_id'] for r in final if r['partition']==part}
            selected=json.loads((run/'final_checkpoint.json').read_text());assert digest(selected['path'])==selected['sha256']
            assert digest(run/'best.keras')==digest(run/state['best_file'])
            checkpoints.append(dict(model=job['model'],stage='final',fold='final',epochs=state['completed_epochs'],selected_epoch=int(re.search(r'(\d+)',state['best_file']).group(1)),best_val_loss=state['best_loss'],checkpoint_sha256=digest(run/'best.keras')))
        stages.append(dict(job=job['id'],model=job['model'],command=job['command'],start_utc=datetime.fromtimestamp(start,timezone.utc).isoformat(),end_utc=datetime.fromtimestamp(end,timezone.utc).isoformat(),wall_seconds=end-start,logged_epoch_seconds=sum(epoch_seconds),logged_epochs=len(epoch_seconds),median_epoch_seconds=float(np.median(epoch_seconds)) if epoch_seconds else None))
    frozen=json.loads((batch/'provenance/final_checkpoints_frozen.json').read_text())
    assert frozen['final_fit_membership_sha256']==plan['final_fit_membership_sha256']
    freeze_time=datetime.fromisoformat(frozen['frozen_utc']).timestamp()
    assert all(datetime.fromisoformat(s['end_utc']).timestamp()<=freeze_time for s in stages if s['command']!='evaluate')
    assert all(datetime.fromisoformat(s['start_utc']).timestamp()>=freeze_time-1 for s in stages if s['command']=='evaluate')
    for model in models:
        assert digest(frozen['checkpoints'][model]['path'])==frozen['checkpoints'][model]['sha256']
        for scope in all_data:
            path=storage/model/('cv/oof_predictions.csv' if scope=='development_oof' else 'final/holdout_evaluation/predictions.csv')
            rows=read(path);expected={r['image_id'] for r in provenance.values() if r['partition']==('development' if scope=='development_oof' else 'holdout')}
            assert len(rows)==len(expected) and {r['image_id'] for r in rows}==expected
            result=[]
            for row in rows:
                source=provenance[row['image_id']];y=int(source['material']=='Teflon');p=float(row['p_teflon'])
                assert int(row['y_true'])==y and int(row['y_pred'])==int(p>=.5) and math.isfinite(p) and 0<=p<=1
                assert row['recording_id']==source['recording_id'] and row['split_sha256']==plan['split_sha256']
                checkpoint=storage/model/(f"cv/fold_{row['fold']}/best.keras" if scope=='development_oof' else 'final/best.keras')
                assert row['checkpoint_sha256']==digest(checkpoint)
                record={k:source[k] for k in ['image_id','recording_id','group_id','material','electrode','cell','source','source_csv_sha256','ch1_sha256','common_grid_sha256','image_sha256','decoded_pixel_sha256']}
                record.update(true_dwt_level=int(source['true_dwt_level']),fold=row['fold'],y_true=y,p_teflon=p,y_pred=int(p>=.5),checkpoint_sha256=row['checkpoint_sha256'])
                result.append(record)
            result.sort(key=lambda r:r['image_id']);records=aggregate(result)
            assert len(records)==(271 if scope=='development_oof' else 67)
            all_data[scope]['image'][model]=result;all_data[scope]['waveform'][model]=records
            inputs[str(path)]=digest(path)
            for level,data in [('image',result),('waveform',records)]:
                write(out/f'predictions/{level}_level/{model}_{scope}.csv',data)
                if scope=='development_oof':
                    for fold in range(1,6):
                        m,_=metrics([r for r in data if r['fold']==str(fold)])
                        fold_metrics.append(dict(model=model,level=level,fold=fold,**m))
            counts.append(dict(model=model,scope=scope,images=len(result),waveforms=len(records),exact_D1_D5_per_waveform=True))
    print('Verified 30 CV stage fits, six final fits and all prediction/checkpoint memberships.',flush=True)
    write(out/'tables/training_stage_durations.csv',stages);write(out/'tables/checkpoint_epochs.csv',checkpoints)
    write(out/'tables/fold_metrics.csv',fold_metrics);write(out/'tables/prediction_coverage.csv',counts)
    pooled=[];class_rows=[];group_rows=[];detail_rows=[];calibration_rows=[];point={};misclassified=[]
    for scope,levels in all_data.items():
        for level,datasets in levels.items():
            for model,data in datasets.items():
                m,bins=metrics(data);point[(scope,level,model)]=m;pooled.append(dict(scope=scope,level=level,model=model,**m))
                for name in ['Nomex','Teflon']:
                    class_rows.append(dict(scope=scope,level=level,model=model,material=name,precision=m[name+'_precision'],recall=m[name+'_recall'],f1=m[name+'_f1'],support=m[name+'_support']))
                calibration_rows.extend(dict(scope=scope,level=level,model=model,**r) for r in bins)
                for cell in ['NP','NF','TP','TF']:
                    part=[r for r in data if r['cell']==cell];gm,_=metrics(part)
                    group_rows.append(dict(scope=scope,level=level,model=model,cell=cell,**gm))
                if level=='image':
                    for detail in range(1,6):
                        dm,_=metrics([r for r in data if r['true_dwt_level']==detail])
                        detail_rows.append(dict(scope=scope,model=model,detail=detail,**dm))
                if level=='waveform' and scope=='holdout':
                    misclassified.extend(dict(model=model,**r) for r in data if r['y_pred']!=r['y_true'])
    write(out/'tables/pooled_metrics.csv',pooled);write(out/'tables/class_metrics.csv',class_rows)
    write(out/'tables/material_electrode_metrics.csv',group_rows);write(out/'tables/detail_level_metrics.csv',detail_rows)
    write(out/'calibration/reliability_bins.csv',calibration_rows)
    if misclassified:write(out/'tables/misclassified_holdout_waveforms.csv',misclassified)
    error_parent_keys={(r['model'],r['recording_id']) for r in misclassified}
    write(out/'tables/misclassified_waveform_scalograms.csv',[dict(model=model,**r)
        for model,data in all_data['holdout']['image'].items() for r in data if (model,r['recording_id']) in error_parent_keys])
    error_images=[dict(model=model,**r) for model,data in all_data['holdout']['image'].items() for r in data if r['y_pred']!=r['y_true']]
    write(out/'tables/misclassified_holdout_images.csv',error_images)
    summaries=[]
    metrics_to_summarize=['accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','sensitivity','specificity','roc_auc','average_precision','brier','ece_10']
    for model in models:
        for level in ['image','waveform']:
            selected=[r for r in fold_metrics if r['model']==model and r['level']==level]
            summary=dict(model=model,level=level,folds=5)
            for key in metrics_to_summarize:
                values=[r[key] for r in selected];summary[key+'_mean']=float(np.mean(values));summary[key+'_sample_sd']=float(np.std(values,ddof=1))
            summaries.append(summary)
    write(out/'tables/fold_mean_sd.csv',summaries)
    ci_rows=[];pair_rows=[];draws={}
    for scope in all_data:
        draws[scope]={}
        for level in ['image','waveform']:
            print(f'Computing matched 5,000-draw waveform-group bootstrap: {scope}, {level}',flush=True)
            values=bootstrap(all_data[scope][level],models);draws[scope][level]=values
            np.savez_compressed(out/f'statistics/bootstrap_{scope}_{level}.npz',**{f'{model}__{key}':v for model,items in values.items() for key,v in items.items()})
            for model in models:
                row=dict(scope=scope,level=level,model=model,draws=5000,grouping='waveform group',groups=271 if scope=='development_oof' else 67)
                for key in ['accuracy','balanced_accuracy','roc_auc']:
                    low,high,invalid=interval(values[model][key]);row.update({key:point[(scope,level,model)][key],key+'_ci_low':low,key+'_ci_high':high,key+'_undefined_draws':invalid})
                if level=='waveform':
                    m=point[(scope,level,model)];low,high=wilson(m['tn']+m['tp'],m['samples']);row.update(accuracy_wilson_low=low,accuracy_wilson_high=high)
                ci_rows.append(row)
            for a,b in itertools.combinations(models,2):
                row=dict(scope=scope,level=level,model_a=a,model_b=b)
                for key in ['accuracy','roc_auc']:
                    difference=values[a][key]-values[b][key];low,high,invalid=interval(difference)
                    row.update({key+'_difference_a_minus_b':point[(scope,level,a)][key]-point[(scope,level,b)][key],key+'_difference_ci_low':low,key+'_difference_ci_high':high,key+'_undefined_draws':invalid})
                if level=='waveform':
                    aa=all_data[scope][level][a];bb=all_data[scope][level][b];assert [r['recording_id'] for r in aa]==[r['recording_id'] for r in bb]
                    ca=np.array([r['y_pred']==r['y_true'] for r in aa]);cb=np.array([r['y_pred']==r['y_true'] for r in bb]);n10=int((ca&~cb).sum());n01=int((~ca&cb).sum())
                    row.update(a_correct_b_wrong=n10,a_wrong_b_correct=n01,mcnemar_exact_p=float(binomtest(n10,n10+n01,.5).pvalue) if n10+n01 else 1.)
                pair_rows.append(row)
        family=[r for r in pair_rows if r['scope']==scope and r['level']=='waveform'];ordered=sorted(family,key=lambda r:r['mcnemar_exact_p']);previous=0.
        for rank,row in enumerate(ordered):
            adjusted=min(1.,max(previous,(len(family)-rank)*row['mcnemar_exact_p']));row['mcnemar_holm_p']=adjusted;previous=adjusted
    write(out/'statistics/confidence_intervals.csv',ci_rows);write(out/'statistics/paired_model_comparisons.csv',pair_rows)
    save(out/'statistics/statistical_policy.json',dict(draws=5000,seed=42,confidence=.95,resampling_unit='waveform group',
        method='Unstratified matched cluster bootstrap, percentile intervals; same draws for every model within endpoint/level',
        multiplicity='Holm across ten waveform McNemar pairs separately for holdout (primary) and development (secondary); bootstrap difference intervals unadjusted descriptive',
        perfect_accuracy='Empirical bootstrap can degenerate to [1,1]; additional Wilson binomial reference interval reported under an independent-Bernoulli-capture assumption; sessions/specimens unverified',
        fold_dependence='Overlapping CV training sets and validation-guided checkpoint choice preclude independent-repetition or untouched nested-CV claims'))
    if analysis_only:
        save(out/'provenance/analysis_audit.json',dict(passed=True,primary_model_folds=25,auxiliary_head_folds=5,final_fit_stages=6,holdout_evaluations=5,source_and_dataset_hashes_match=True,prediction_files_sha256=inputs,final_checkpoint_freeze_precedes_holdout=True,cnn_fit_or_predict_called=False))
        return
    # Descriptive comparison with the earlier image-level experiment only.
    previous_file=ROOT/'analysis/model_comparison_20261112_corrected_resnet/model_metrics.csv'
    previous=read(previous_file);aliases={'Small CNN':'small_cnn','MobileNetV3-Small (frozen)':'mobilenetv3_small_frozen','MobileNetV3-Small (fine-tuned)':'mobilenetv3_small_finetuned','VGG16':'vgg16','ResNet50 (corrected fine-tuned)':'resnet50_corrected'}
    old_rows=[]
    for row in previous:
        if row['model'] not in aliases:continue
        model=aliases[row['model']];m=point[('development_oof','image',model)]
        old_rows.append(dict(model=model,previous_development_images=int(row['samples']),corrected_development_images=1355,previous_image_accuracy=float(row['accuracy']),corrected_image_accuracy=m['accuracy'],previous_image_auc=float(row['auc']),corrected_image_auc=m['roc_auc'],interpretation='Descriptive only: dataset composition, preprocessing, grouping and partitioning differ; no single-cause attribution'))
    assert len(old_rows)==5
    write(out/'tables/previous_versus_corrected_descriptive.csv',old_rows)
    # Bring forward compact fixed evidence; large images/checkpoints stay in original local storage.
    for name in ['dataset_distribution.csv','class_distribution.csv','electrode_distribution.csv','detail_level_distribution.csv','fold_distribution.csv','holdout_distribution.csv','model_configuration_comparison.csv','preprocessing_config.json','leakage_verification.json','shortcut_screen.json','split_reconstruction.json']:
        shutil.copyfile(prep/name,out/'provenance'/name)
    shutil.copyfile(batch/'configurations/architecture_parameter_counts.csv',out/'tables/architecture_parameter_counts.csv')
    figure_records=[]
    def figure(fig,name,caption,sources):
        for ext in ['pdf','png']:fig.savefig(out/'figures'/f'{name}.{ext}',dpi=300)
        plt.close(fig)
        figure_records.append(dict(figure=name,caption=caption,data_sources=sources,pdf_sha256=digest(out/'figures'/f'{name}.pdf'),png_sha256=digest(out/'figures'/f'{name}.png')))
    def curve_axes(kind,scope):
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for ax,level in zip(axes,['image','waveform']):
            for i,model in enumerate(models):
                data=all_data[scope][level][model];y=[r['y_true'] for r in data];p=[r['p_teflon'] for r in data]
                if kind=='roc':x,v,_=roc_curve(y,p);label=f"{LABELS[model]} ({point[(scope,level,model)]['roc_auc']:.3f})"
                else:v,x,_=precision_recall_curve(y,p);label=f"{LABELS[model]} ({point[(scope,level,model)]['average_precision']:.3f})"
                ax.plot(x,v,color=COLORS[i],label=label)
            if kind=='roc':ax.plot([0,1],[0,1],':',color='gray')
            ax.set(xlabel='False-positive rate' if kind=='roc' else 'Recall (Teflon)',ylabel='True-positive rate' if kind=='roc' else 'Precision (Teflon)',title=f'{scope.replace("_"," ").title()} — {level}',xlim=(0,1),ylim=(0,1.02));ax.legend(fontsize=7)
        return fig
    for scope in all_data:
        for kind in ['roc','pr']:
            figure(curve_axes(kind,scope),f'{scope}_{kind}',f'{scope}: {kind.upper()} curves at image and waveform levels; legend reports ROC-AUC or average precision.',['tables/pooled_metrics.csv',f'predictions/*/*_{scope}.csv'])
        for level in ['image','waveform']:
            fig,axes=plt.subplots(2,3,figsize=(11,7),layout='constrained')
            for ax,model in zip(axes.flat,models):
                m=point[(scope,level,model)];matrix=np.array([[m['tn'],m['fp']],[m['fn'],m['tp']]])
                ax.imshow(matrix,cmap='Blues')
                for (i,j),v in np.ndenumerate(matrix):ax.text(j,i,str(v),ha='center',va='center')
                ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Nomex','Teflon'],yticklabels=['Nomex','Teflon'],xlabel='Predicted class',ylabel='True class',title=LABELS[model])
            axes.flat[-1].axis('off')
            figure(fig,f'{scope}_{level}_confusion',f'{scope} {level}-level confusion counts for the five fixed configurations.',['tables/pooled_metrics.csv'])
            fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
            selected=[r for r in ci_rows if r['scope']==scope and r['level']==level]
            for ax,key in zip(axes,['accuracy','roc_auc']):
                means=np.array([r[key] for r in selected]);low=np.array([r[key+'_ci_low'] for r in selected]);high=np.array([r[key+'_ci_high'] for r in selected])
                ax.errorbar(means,np.arange(5),xerr=np.maximum(0,np.vstack([means-low,high-means])),fmt='o',capsize=3,color=COLORS[0])
                ax.set(yticks=np.arange(5),yticklabels=[LABELS[m] for m in models],xlabel=key.replace('_',' ').title()+' (fraction)',title=f'{scope} — {level}',xlim=(max(0,float(low.min())-.05),1.02));ax.invert_yaxis()
            figure(fig,f'{scope}_{level}_intervals',f'{scope} {level}: point estimates with 95% conditional waveform-group bootstrap intervals; perfect empirical outcomes can produce degenerate intervals.',['statistics/confidence_intervals.csv'])
            fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
            for ax,material in zip(axes,['Nomex','Teflon']):
                for i,key in enumerate(['precision','recall','f1']):
                    values=[point[(scope,level,m)][material+'_'+key] for m in models]
                    ax.bar(np.arange(5)+(i-1)*.24,values,width=.24,label=key)
                ax.set(xticks=np.arange(5),xticklabels=[LABELS[m] for m in models],ylabel='Score (fraction)',title=f'{scope} {level} — {material}',ylim=(0,1.05));ax.tick_params(axis='x',rotation=30);ax.legend()
            figure(fig,f'{scope}_{level}_class_scores',f'{scope} {level}: class-wise precision, recall and F1 at threshold 0.5.',['tables/class_metrics.csv'])
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for ax,level in zip(axes,['image','waveform']):
            ax.plot([.5,1],[.5,1],':',color='gray')
            for i,model in enumerate(models):
                bins=[r for r in calibration_rows if r['scope']==scope and r['level']==level and r['model']==model]
                ax.plot([r['confidence'] for r in bins],[r['accuracy'] for r in bins],marker='o',color=COLORS[i],label=LABELS[model])
            ax.set(xlabel='Mean predicted-class confidence',ylabel='Observed accuracy',title=f'{scope} — {level}',xlim=(.48,1.02),ylim=(0,1.02));ax.legend(fontsize=7)
        figure(fig,f'{scope}_reliability',f'{scope}: reliability in the original ten equal-width confidence bins on [0.5,1].',['calibration/reliability_bins.csv'])
    # Fold histories and ROC curves use actual saved histories/predictions only.
    for model in models+['resnet50_head']:
        fig,axes=plt.subplots(2,5,figsize=(17,6),layout='constrained')
        for fold in range(1,6):
            history=json.loads((storage/model/f'cv/fold_{fold}/training_history.json').read_text())
            for row,key in enumerate(['accuracy','loss']):
                ax=axes[row,fold-1]
                for prefix,label in [('', 'Training'),('val_','Validation')]:ax.plot(np.arange(1,len(history[key])+1),history[prefix+key],label=label)
                ax.set(xlabel='Epoch',ylabel=key.title(),title=f'Fold {fold}');ax.legend(fontsize=7)
        figure(fig,f'{model}_fold_learning_curves',f'{LABELS[model]}: actual per-fold training and validation accuracy/loss; differing lengths reflect recorded stopping.',['tables/checkpoint_epochs.csv',f'local run storage/{model}/cv/fold_*/training_history.json'])
        if model not in models:continue
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for ax,level in zip(axes,['image','waveform']):
            for fold in range(1,6):
                data=[r for r in all_data['development_oof'][level][model] if r['fold']==str(fold)]
                fpr,tpr,_=roc_curve([r['y_true'] for r in data],[r['p_teflon'] for r in data]);ax.plot(fpr,tpr,label=f'Fold {fold}')
            ax.plot([0,1],[0,1],':',color='gray');ax.set(xlabel='False-positive rate',ylabel='True-positive rate',title=LABELS[model]+' — '+level);ax.legend()
        figure(fig,f'{model}_fold_roc',f'{LABELS[model]}: fold-wise development ROC curves at both levels.',['tables/fold_metrics.csv',f'predictions/*/{model}_development_oof.csv'])
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for ax,model in zip(axes.flat,models+['resnet50_head']):
        h=json.loads((storage/model/'final/training_history.json').read_text())
        ax.plot(np.arange(1,len(h['loss'])+1),h['loss'],label='Training loss');ax.plot(np.arange(1,len(h['val_loss'])+1),h['val_loss'],label='Validation loss')
        ax.set(xlabel='Epoch',ylabel='Binary cross-entropy plus implemented regularization',title=LABELS[model]);ax.legend(fontsize=7)
    figure(fig,'final_fit_learning_curves','Actual final-stage learning curves; validation is development-only, not the locked holdout.',['tables/checkpoint_epochs.csv','local run storage/*/final/training_history.json'])
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,level in zip(axes,['image','waveform']):
        for i,(scope,key) in enumerate(itertools.product(['development_oof','holdout'],['accuracy','balanced_accuracy'])):
            ax.bar(np.arange(5)+(i-1.5)*.19,[point[(scope,level,m)][key] for m in models],width=.19,label=f'{scope} {key}')
        ax.set(xticks=np.arange(5),xticklabels=[LABELS[m] for m in models],ylabel='Score (fraction)',title=level.title()+' endpoints',ylim=(0,1.05));ax.tick_params(axis='x',rotation=30);ax.legend(fontsize=7)
    figure(fig,'model_performance_comparison','Image/waveform accuracy and balanced accuracy, separating development OOF and locked holdout.',['tables/pooled_metrics.csv'])
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,scope in zip(axes,['development_oof','holdout']):
        for i,model in enumerate(models):
            data=[r for r in detail_rows if r['scope']==scope and r['model']==model]
            ax.plot([r['detail'] for r in data],[r['accuracy'] for r in data],marker='o',color=COLORS[i],label=LABELS[model])
        ax.set(xticks=[1,2,3,4,5],xlabel='True db2 detail level',ylabel='Image accuracy (fraction)',title=scope,ylim=(0,1.05));ax.legend(fontsize=7)
    figure(fig,'detail_level_performance','Image-level accuracy by true detail level; all five levels remain in the predefined waveform aggregation.',['tables/detail_level_metrics.csv'])
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,(scope,level) in zip(axes.flat,itertools.product(['development_oof','holdout'],['image','waveform'])):
        matrix=np.array([[next(r['accuracy'] for r in group_rows if r['scope']==scope and r['level']==level and r['model']==m and r['cell']==c) for c in ['NP','NF','TP','TF']] for m in models])
        ax.imshow(matrix,vmin=0,vmax=1,cmap='Blues')
        for (i,j),v in np.ndenumerate(matrix):ax.text(j,i,f'{v:.2f}',ha='center',va='center')
        ax.set(xticks=range(4),xticklabels=['Nomex-pointed','Nomex-flat','Teflon-pointed','Teflon-flat'],yticks=range(5),yticklabels=[LABELS[m] for m in models],title=f'{scope} — {level} accuracy');ax.tick_params(axis='x',rotation=25)
    figure(fig,'material_electrode_performance','Accuracy by audited material/electrode configuration. Each subgroup is single-class; subgroup ROC-AUC is undefined.',['tables/material_electrode_metrics.csv'])
    # Actual augmentation previews (one saved training example per material/model).
    for model in models:
        examples=[]
        for material in ['Nomex','Teflon']:
            path=sorted((storage/model/'cv/fold_1/augmented_samples'/material).glob('*.json'))[0];examples.append(json.loads(path.read_text()))
        fig,axes=plt.subplots(2,6,figsize=(15,5),layout='constrained')
        for row,example in enumerate(examples):
            paths=[('Original',example['original_preview'])]+[(s['operation'],s['preview_path']) for s in example['stages']]+[('Final',example['augmented_preview'])]
            for ax,(title,path) in zip(axes[row],paths):ax.imshow(plt.imread(path));ax.set_title(title.replace('_',' '),fontsize=8);ax.axis('off')
        figure(fig,f'{model}_augmentation_examples',f'{LABELS[model]}: saved fold-1 training-only Nomex/Teflon augmentation examples in actual operation order; image perturbations are not new recordings.',['local run storage/'+model+'/cv/fold_1/augmentation_samples_manifest.json'])
    # Correct/incorrect waveform examples retain all five actual input scalograms.
    example_rows=[]
    for model in models:
        for correct in [True,False]:
            candidates=[r for r in all_data['holdout']['waveform'][model] if (r['y_pred']==r['y_true'])==correct]
            if candidates:example_rows.append((model,correct,candidates[0]))
    fig,axes=plt.subplots(len(example_rows),5,figsize=(11,2.3*len(example_rows)),layout='constrained',squeeze=False)
    for row,(model,correct,record) in enumerate(example_rows):
        for detail,ax in enumerate(axes[row],1):
            source=next(r for r in provenance.values() if r['recording_id']==record['recording_id'] and int(r['true_dwt_level'])==detail)
            ax.imshow(plt.imread(source['image_path_absolute']));ax.axis('off');ax.set_title(f'D{detail}; p={record["p_D"+str(detail)]:.3f}',fontsize=8)
        axes[row,0].text(0,1.20,f'{LABELS[model]} — {"correct" if correct else "incorrect"}; true {record["material"]}; {record["source"]}; mean p={record["p_teflon"]:.3f}',transform=axes[row,0].transAxes,fontsize=8)
    figure(fig,'actual_correct_incorrect_waveforms','Deterministically first sorted correct/incorrect holdout waveform per model, where present; all five associated scalograms and their probabilities are shown. These examples do not replace complete metrics.',['predictions/waveform_level/*_holdout.csv','provenance/image provenance manifest (local Phase 1)'])
    selected=next(r for r in all_data['holdout']['waveform']['small_cnn'] if r['y_pred']!=r['y_true'])
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    for i,model in enumerate(models):
        record=next(r for r in all_data['holdout']['waveform'][model] if r['recording_id']==selected['recording_id'])
        ax.plot(range(1,7),[record['p_D'+str(d)] for d in range(1,6)]+[record['p_teflon']],marker='o',color=COLORS[i],label=LABELS[model])
    ax.axhline(.5,linestyle=':',color='gray');ax.set(xticks=range(1,7),xticklabels=['D1','D2','D3','D4','D5','Arithmetic mean'],ylabel='Predicted Teflon probability',xlabel='Input view and predefined aggregation',title=f'Actual holdout parent; true {selected["material"]}',ylim=(0,1.02));ax.legend(fontsize=8)
    figure(fig,'waveform_probability_aggregation','Five actual scalogram probabilities and their arithmetic mean for the same holdout parent across models; no threshold tuning.',['predictions/waveform_level/*_holdout.csv'])
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    training_stages=[s for s in stages if s['command']!='evaluate']
    ax.barh(range(len(training_stages)),[s['wall_seconds']/3600 for s in training_stages],color=COLORS[0]);ax.set(yticks=range(len(training_stages)),yticklabels=[s['job'] for s in training_stages],xlabel='Wall duration (hours)',title='Actual sequential stage durations');ax.invert_yaxis()
    figure(fig,'training_stage_durations','Wall times derived from local stage log-start timestamps and completion-file modification times; logged epoch totals are reported separately.',['tables/training_stage_durations.csv'])
    for stem in ['dataset_distribution','representative_waveforms_and_D1_D5']:
        for ext in ['png','pdf']:shutil.copyfile(prep/f'{stem}.{ext}',out/'figures'/f'{stem}.{ext}')
        figure_records.append(dict(figure=stem,caption='Verified Phase 1 '+stem.replace('_',' ')+'.',data_sources=['local Phase 1 dataset preparation'],pdf_sha256=digest(out/'figures'/f'{stem}.pdf'),png_sha256=digest(out/'figures'/f'{stem}.png')))
    shutil.copyfile(prep/'waveform_to_scalogram.svg',out/'figures/waveform_to_scalogram.svg')
    write(out/'provenance/figure_sources.csv',figure_records)
    # Separate report documents: no manuscript, prior result or trained file is modified.
    package=out/'manuscript_results_package'
    summary_lines=[]
    for model in models:
        image=point[('holdout','image',model)];wave=point[('holdout','waveform',model)]
        summary_lines.append(f"- {LABELS[model]}: locked-holdout image accuracy {image['accuracy']:.2%}; waveform accuracy {wave['accuracy']:.2%}; waveform ROC-AUC {wave['roc_auc']:.4f}.")
    summary='\n'.join(summary_lines)
    caution=('These are internal source-waveform-grouped results. Acquisition-only balanced accuracy was 100%, baseline-only 91.21% and rendering-bound-only 91.67%. '
        'No verified specimen/session independence or external validation is established. The exact historical manifest from the other computer is unavailable; the current frozen split is a documented deterministic reconstruction. '
        'Waveform aggregation averages exactly D1–D5 at threshold 0.5; high aggregate performance must be reported alongside the substantially lower image-level scores.')
    uncertainty=('A 5,000-draw, seed-42, matched unstratified waveform-group bootstrap supplies conditional percentile intervals and paired accuracy/AUC differences. '
        'Images remain clustered within waveform groups. Exact waveform McNemar p-values use Holm correction over ten pairs separately within holdout and development endpoint families. '
        'Difference intervals are unadjusted descriptive intervals. CV training sets overlap and validation guides checkpoint selection; fold SDs are descriptive. '
        'For 67/67 correct outcomes, empirical bootstrap intervals degenerate to [1,1]. The additional Wilson binomial reference interval is approximately [94.6%,100%], conditional on an independent-Bernoulli-capture assumption that does not establish specimen/session independence.')
    files={
        'RESULTS.md':f'# Corrected waveform-grouped CNN results\n\nAll 25 primary model–fold results, five auxiliary ResNet head folds, six final-fit stages and five holdout evaluations completed and passed the post-training audit.\n\n{summary}\n\n{caution}\n\nEditable numerical outputs are in `../tables/`, `../statistics/` and `../predictions/`. The figure gallery is `ASSET_GALLERY.html`.\n',
        'EXECUTIVE_SUMMARY.md':f'# Executive summary\n\nThe corrected dataset contains 338 eligible waveform parents and 1,690 selected images. Development contains 271 parents/1,355 images; the locked holdout contains 67 parents/335 images.\n\n{summary}\n\n{caution}\n\n{uncertainty}\n',
        'DATASET_AUDIT.md':f'# Dataset audit\n\n400 original CSVs minus 54 duplicate CH1 traces and eight invalid traces yield 338 parents. Exactly true db2 D1–D5 per parent yields 1,690 selected scalograms. Nomex has 147 parents/735 images; Teflon has 191/955. Data/preprocessing/split integrity hashes were rechecked before post-processing. Each completed primary model has exactly 1,355/271 OOF image/waveform predictions and 335/67 holdout predictions.\n\n{caution}\n',
        'LEAKAGE_VERIFICATION.md':'# Leakage verification\n\nAll Phase 1 120 cross-boundary checks remain zero. The eight-key final-fit boundary check remains zero. Every effective CV training/validation membership exactly matches the frozen split, and every final-fit membership matches the frozen development-only 216/55-parent assignment. No holdout member is used in fitting or checkpoint selection. Each model uses the same split hash. Prediction labels, image/group/recording identities, five detail levels, checkpoint hashes and thresholds were rechecked. All six final-fit jobs completed before checkpoint freezing and first holdout scoring.\n\nExact hashes and the saved zero-lag similarity screen do not eliminate acquisition confounding or prove independent specimens/sessions.\n',
        'MODEL_CONFIGURATION_COMPARISON.md':'# Model configuration comparison\n\nActual model-specific settings and parameter counts are retained in the copied configuration tables and training provenance. All primary models use the approved November architectures/optimization settings. VGG16 retains historical unit-scale inputs and has effective L2 zero despite an unused historical l2=0.01 field. Corrected ResNet uses its official ImageNet preprocessing and fresh matching head stage; MobileNet fine-tunes its fresh matching frozen stage. Batch normalization remains frozen. No previous PD checkpoints initialize this experiment. The storage path was shortened to avoid Windows MAX_PATH; model, preprocessing and augmentation rules were unchanged.\n',
        'TRAINING_COMPLETION_REPORT.md':f'# Training completion report\n\nThe sequential queue completed 17/17 jobs: six five-fold CV jobs (25 primary endpoints plus five ResNet head stages), six final fits and five locked-holdout evaluations. All 30 fold checkpoint/prediction completion hashes and all six final checkpoints were verified. Selected epochs, stopping lengths and wall times are in `checkpoint_epochs.csv` and `training_stage_durations.csv`. Actual held-out evaluation was performed once per final configuration; this results builder only reads predictions and never loads a CNN or calls inference/fit.\n\nFinal membership retained 216 training/55 validation development parents. Training used native Windows CPU TensorFlow; the GT 710 was not used for TensorFlow acceleration. Start-of-stage RAM snapshots are available in original runs; peak memory was not recorded and is not invented.\n',
        'STATISTICAL_ANALYSIS.md':f'# Statistical analysis\n\n{uncertainty}\n\nPer-fold metrics and sample SDs, pooled OOF results and locked-holdout results are separate outputs. Single-class material/electrode subgroup ROC-AUC and average precision are undefined and saved as blank/null. ECE uses ten equal-width predicted-class-confidence bins on [0.5,1]. PR results are average precision, explicitly labeled, rather than silently substituted trapezoidal PR area.\n',
        'LIMITATIONS.md':f'# Limitations\n\n{caution}\n\n{uncertainty}\n\nThe dataset retains its natural class imbalance and original unweighted loss. Image-level difficulty differs across true detail levels; all five were predefined, without post-holdout representation selection. Previous-versus-corrected comparisons are descriptive because composition, preprocessing and partitioning changed simultaneously. Internal holdout scores must not be used to revise settings and then described as untouched evaluation. No energy/entropy or MG experiment or manuscript was modified.\n',
        'REPRODUCIBILITY_GUIDE.md':f'# Reproducibility guide\n\nRead the active plan, local Phase 1 preparation manifest and this package provenance. Frozen split SHA-256: `{plan["split_sha256"]}`. Preserve the original raw CSVs, verified images, supplementary provenance and effective memberships. The local fit-artifact root is documented in the active plan; full checkpoints remain local. Run this results builder into a new directory with `--batch` and `--out`; it reads saved predictions/checkpoints and performs no retraining or holdout rescoring. Every produced artifact has a hash in ARTIFACT_MANIFEST.json, and every figure has a numeric-source record. Bootstrap draw arrays are preserved in statistics/*.npz. Publication remains subject to review/approval.\n',
    }
    methodology=batch/'methodology_draft_20261209/METHODOLOGY_DRAFT.md'
    shutil.copyfile(methodology,out/'provenance/HISTORICAL_PROTOCOL_DRAFT_20261209.md')
    files['METHODOLOGY.md']='''# Executed methodology

The binary target is Nomex (0) versus Teflon (1). Four audited material/electrode configurations supply 400 original CH1 CSV files. Excluding 54 duplicate CH1 traces and eight invalid traces retained 338 content-distinct waveform parents. Each parent supplies exactly five true db2 D1–D5 scalograms; these 1,690 correlated images are not independent laboratory recordings.

CH1 is converted to a common half-open physical window [−1.5,+2) microseconds at 1.25 GS/s (0.8 ns; 4,375 samples). Exact commensurate alignment and full real-sample coverage are required. Sources at twice the target rate use the recorded 81-tap Kaiser FIR (beta 8.6) before decimation; sources already at target rate use aligned sample selection. The median of [−1,−0.5) microseconds is subtracted per record. No wavelet denoising or cross-record fitted preprocessing is used.

Five-level db2 decomposition with symmetric extension selects true D1–D5 using coeffs[−level]. Real Morlet CWT uses scales 2–127 on each decimated detail sequence. Absolute coefficient magnitude is min–max normalized per image, mapped through Jet RGB and bilinearly resized to 224×224 without axes, labels, legends or color bars. Scale rows are coefficient-sequence coordinates, not direct RF band-center labels. The CNN loader retains nearest resizing and float32 RGB/255.

The frozen deterministic reconstruction uses the historical code, seeds 42/43 and exact verified inventory row order. It contains 271 development parents/1,355 images and 67 locked-holdout parents/335 images. The old computer's exact manifest is unavailable for direct comparison. Each development parent is validation once and training in the other four folds. D1–D5 remain together within each fold. All five configurations use identical fixed membership, fresh random/ImageNet initialization and effective CV seeds 43–47. The new frozen MobileNet fold initializes its matching fine-tuned branch; a fresh ResNet head initializes its matching fine-tuned branch. No old PD or preflight checkpoint initializes primary training.

The five configurations are Small CNN, frozen/fine-tuned MobileNetV3-Small, fine-tuned VGG16 and corrected fine-tuned ResNet50. Model-specific batch sizes, rates, dropout, epoch limits and patience are recorded in configuration tables. Adam and unweighted binary cross-entropy preserve the natural imbalance. Small CNN uses three 3×3 ReLU convolution blocks (16/32/64), max pooling, global average pooling, dropout and a sigmoid head. Transfer models use global average pooling, dropout and one sigmoid Teflon output. VGG16 fine-tunes from block5_conv1 with historical unit-scale inputs and effective L2 zero. MobileNet applies in-model scaling to [−1,1]. Corrected ResNet applies official ImageNet preprocessing after augmentation. Actual late-layer trainability lists and parameter counts are retained; MobileNet/ResNet batch normalization is frozen.

Training-only augmentation composes a horizontal shift of up to 3%, row and column masks of up to 15%, and Gaussian RGB perturbation with coefficient 0.05 multiplied by current absolute pixel intensity. Each enabled operation runs per training transform; images are clipped to [0,1]. No rotations, flips, zooms or vertical stretching are added. Validation and holdout remain unaugmented. Saved examples and ledgers preserve parent IDs and recipes, including possible prefetched inputs; augmentation is not extra laboratory data.

Best checkpoint selection minimizes development validation loss. Early-stop patience is model specific; LR reduction uses a separate 1e−4 improvement threshold and patience floor(early-stop patience/2), with factors 0.1 (Small/MobileNet/VGG) or 0.2 (ResNet) and LR floor 1e−7. Completed-epoch models, optimizer/LR/stopping state and histories are committed transactionally. Source/split hash changes reject recovery. A partial interrupted epoch is repeated; stochastic input order is not claimed bit-identical after restart.

Phase 1 checked 120 exact cross-boundary overlaps over eight identities/hashes and verified parent/detail completeness. Runtime guards verify split/PNG integrity and fit membership; the supervisor verifies frozen source/data hashes between stages. All 30 CV stage fits (25 primary plus five ResNet head stages) completed. Final fits used the same frozen development-only 216-parent/1,080-image training and 55-parent/275-image validation split, seed 142. They did not refit on all 271 development parents. All six final stages completed before the five selected final checkpoints were frozen and each configuration scored the locked holdout once.

Image decisions use Teflon probability at threshold 0.5. Waveform decisions use the arithmetic mean of exactly D1–D5 probabilities at the same threshold. Fold means/sample SDs, pooled development OOF and locked holdout are reported separately at image and waveform levels. Saved predictions supply balanced accuracy, class/macro/weighted scores, ROC-AUC, average precision, Brier score and ten-bin predicted-class-confidence ECE. No model was retrained or rescored to build these extended summaries. Statistical uncertainty uses the executed policy in STATISTICAL_ANALYSIS.md.

Acquisition-only, baseline-only and rendering-bound-only development diagnostic balanced accuracies are 100%, 91.21% and 91.67%. Common-grid conversion and exact-hash overlap exclusion do not remove all acquisition effects or establish specimen/session independence. Current results describe internal cohort evaluation. No manuscript, energy/entropy investigation or MG experiment was modified.
'''
    for name,text in files.items():(package/name).write_text(text,encoding='utf-8')
    captions=['# Figure captions','']+[f"**{r['figure']}.** {r['caption']} Data: {', '.join(r['data_sources'])}." for r in figure_records]
    (package/'FIGURE_CAPTIONS.md').write_text('\n\n'.join(captions)+'\n',encoding='utf-8')
    table_paths=sorted((out/'tables').glob('*.csv'))+sorted((out/'statistics').glob('*.csv'))
    (package/'TABLE_CAPTIONS.md').write_text('# Table captions\n\n'+'\n\n'.join(f'**{p.name}.** {p.stem.replace("_"," ").capitalize()}; generated from the verified corrected-study predictions/configuration records.' for p in table_paths)+'\n',encoding='utf-8')
    # Manuscript-ready editable Markdown tables and browsable HTML gallery.
    table_text=['# Manuscript tables','']
    for path in table_paths:
        rows=read(path)
        if not rows:continue
        fields=list(rows[0]);table_text+=['## '+path.stem.replace('_',' '),'','| '+' | '.join(fields)+' |','| '+' | '.join('---' for _ in fields)+' |']
        table_text+=['| '+' | '.join(str(r[k]).replace('|','/') for k in fields)+' |' for r in rows];table_text+=['']
    (package/'MANUSCRIPT_TABLES.md').write_text('\n'.join(table_text),encoding='utf-8')
    gallery=['<!doctype html><html><head><meta charset="utf-8"><title>Corrected CNN results gallery</title><style>body{font:16px/1.5 Georgia,serif;max-width:1200px;margin:auto;padding:30px;color:#17232b}img{max-width:100%;height:auto}figure{margin:30px 0 60px}figcaption{font:14px/1.5 Arial,sans-serif}table{border-collapse:collapse;width:100%;font:14px Arial}td,th{border:1px solid #ccc;padding:9px;text-align:left}th{background:#eef2f4}a{color:#174b6b}</style></head><body><h1>Corrected waveform-grouped CNN results</h1><p>Training and holdout scoring complete; post-training statistics use saved predictions only.</p><table><tr><th>Model</th><th>Holdout image accuracy</th><th>Holdout waveform accuracy</th><th>Waveform ROC-AUC</th></tr>']
    for model in models:
        im=point[('holdout','image',model)];wv=point[('holdout','waveform',model)]
        gallery.append(f'<tr><td>{LABELS[model]}</td><td>{im["accuracy"]:.2%}</td><td>{wv["accuracy"]:.2%}</td><td>{wv["roc_auc"]:.4f}</td></tr>')
    gallery+=['</table><p>'+html.escape(caution)+'</p><p>'+html.escape(uncertainty)+'</p>']
    for r in figure_records:gallery.append(f'<figure><img loading="lazy" src="../figures/{r["figure"]}.png" alt="{html.escape(r["caption"],quote=True)}"><figcaption>{html.escape(r["caption"])} <a href="../figures/{r["figure"]}.pdf">PDF</a></figcaption></figure>')
    gallery.append('</body></html>');(package/'ASSET_GALLERY.html').write_text('\n'.join(gallery),encoding='utf-8')
    save(out/'provenance/post_training_audit.json',dict(passed=True,primary_model_folds=25,auxiliary_head_folds=5,final_fit_stages=6,holdout_evaluations=5,complete_D1_D5_coverage=True,all_prediction_labels_and_thresholds_verified=True,
        effective_memberships_match=True,checkpoint_completion_hashes_verified=True,final_checkpoint_freeze_precedes_holdout=True,source_and_dataset_hashes_match=True,holdout_recomputed=False,cnn_fit_or_predict_called=False))
    save(out/'provenance/results_sources.json',dict(prediction_files_sha256=inputs,builder_sha256=digest(__file__),training_sources_sha256=plan['source_sha256'],previous_comparison_sha256=digest(previous_file),plan_sha256=digest(batch/'plan.json'),frozen_checkpoint_manifest_sha256=digest(batch/'provenance/final_checkpoints_frozen.json')))
    files=sorted(p for p in out.rglob('*') if p.is_file() and 'plot_cache' not in p.parts)
    save(out/'ARTIFACT_MANIFEST.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),files={p.relative_to(out).as_posix():digest(p) for p in files},figure_pairs=len(figure_records),primary_models=5,stage='POST_TRAINING_RESULTS_COMPLETE_AWAITING_REVIEW'))
    print(json.dumps(dict(output=str(out),figure_pairs=len(figure_records),tables=len(table_paths),files=len(files),holdout_summary=summary_lines),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--batch',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--analysis-only',action='store_true')
    args=parser.parse_args();build(args.batch.resolve(),args.out.resolve(),args.analysis_only)
