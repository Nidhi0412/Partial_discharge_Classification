"""Publication figures and prose from the audited saved predictions."""
from pathlib import Path
import json,csv,hashlib,html,itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve,precision_recall_curve
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'analysis/cnn_db2_D1_D5_final/phase2_20261209_04'
O=B/'ieee_publication_20261210'
MODELS=['small_cnn','mobilenetv3_small_frozen','mobilenetv3_small_finetuned','vgg16','resnet50_corrected']
NAMES=['Small CNN','MobileNet (frozen)','MobileNet (fine-tuned)','VGG16','ResNet50']
C=['#222222','#0072B2','#009E73','#D55E00','#CC79A7'];LS=['-','--','-.',':','-'];MK=['o','s','^','D','v']
records=[];qa=[]
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def wr(p,rows):
    with Path(p).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2),encoding='utf-8')
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'lines.linewidth':1.1,'axes.linewidth':.6,'savefig.facecolor':'white'})
P=read(O/'tables/pooled_metrics.csv');CI=read(O/'statistics/confidence_intervals.csv');CAL=read(O/'calibration/reliability_bins.csv')
point={(r['scope'],r['level'],r['model']):r for r in P}
DATA={(s,l,m):read(O/f'predictions/{l}_level/{m}_{s}.csv') for s in ['development_oof','holdout'] for l in ['image','waveform'] for m in MODELS}
for col in ['single_column','double_column']:(O/'figures'/col).mkdir(exist_ok=True)
(O/'quality_review').mkdir(exist_ok=True)
def figsetup(col,nrows=1,ncols=1,height=3.6):
    fig,axes=plt.subplots(nrows,ncols,figsize=(3.5 if col=='single_column' else 7.16,height),squeeze=False,layout='constrained')
    fig.set_constrained_layout_pads(w_pad=.045,h_pad=.045,wspace=.12,hspace=.12)
    return fig,axes
def legend(ax):ax.legend(loc='upper center',bbox_to_anchor=(.5,-.25),ncol=2,frameon=False,handlelength=2,columnspacing=.8)
def export(fig,name,col,caption,source):
    # Matplotlib creates out-of-view ticks but does not paint them. Exclude those
    # labels explicitly so the geometry audit covers only rendered text.
    fig.canvas.draw()
    for ax in fig.axes:
        for axis,limits in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
            for tick in axis.get_major_ticks():
                if not ax.axison or not min(limits)<=tick.get_loc()<=max(limits):
                    tick.label1.set_visible(False);tick.label2.set_visible(False)
    fig.canvas.draw();ren=fig.canvas.get_renderer();bounds=fig.bbox;bad=[];texts=[]
    from matplotlib.text import Text
    for a in fig.findobj(Text):
        if not a.get_visible() or not a.get_text().strip():continue
        box=a.get_window_extent(ren)
        if box.width==0 or box.height==0:continue
        if box.x0<-.5 or box.y0<-.5 or box.x1>bounds.x1+.5 or box.y1>bounds.y1+.5:bad.append(a.get_text())
        texts.append((a.get_text(),box))
    overlaps=[]
    for i,(t,a) in enumerate(texts):
        for u,b in texts[i+1:]:
            if min(a.x1,b.x1)-max(a.x0,b.x0)>2 and min(a.y1,b.y1)-max(a.y0,b.y0)>2:overlaps.append([t,u])
    stem=O/'figures'/col/name
    fig.savefig(stem.with_suffix('.pdf'),bbox_inches=None);fig.savefig(stem.with_suffix('.png'),dpi=650,bbox_inches=None)
    qa.append(dict(figure=name,column=col,width_inches=fig.get_figwidth(),height_inches=fig.get_figheight(),clipped_text=bad,text_overlap_candidates=overlaps))
    records.append(dict(figure=name,column=col,caption=caption,source=source,pdf=str(stem.with_suffix('.pdf').relative_to(O)),png=str(stem.with_suffix('.png').relative_to(O))))
    plt.close(fig)

for scope,level in itertools.product(['development_oof','holdout'],['image','waveform']):
    label=('Development OOF' if scope=='development_oof' else 'Holdout')+' / '+level
    for col in ['single_column','double_column']:
        for kind in ['roc','precision_recall','reliability']:
            fig,aa=figsetup(col);ax=aa[0,0]
            for i,m in enumerate(MODELS):
                rows=DATA[scope,level,m];y=[int(r['y_true']) for r in rows];p=[float(r['p_teflon']) for r in rows]
                if kind=='roc':x,v,_=roc_curve(y,p)
                elif kind=='precision_recall':v,x,_=precision_recall_curve(y,p)
                else:
                    bins=[r for r in CAL if (r['scope'],r['level'],r['model'])==(scope,level,m)]
                    x=[float(r['confidence']) for r in bins];v=[float(r['accuracy']) for r in bins]
                ax.plot(x,v,color=C[i],ls=LS[i],marker=MK[i] if kind=='reliability' else None,ms=3,label=NAMES[i])
            if kind=='roc':ax.plot([0,1],[0,1],color='.6',ls=':',lw=.7)
            if kind=='reliability':ax.plot([.5,1],[.5,1],color='.6',ls=':',lw=.7)
            ax.set(xlabel={'roc':'False-positive rate','precision_recall':'Recall (Teflon)','reliability':'Mean predicted-class confidence'}[kind],ylabel={'roc':'True-positive rate','precision_recall':'Precision (Teflon)','reliability':'Observed accuracy'}[kind],xlim=(.48 if kind=='reliability' else -.02,1.02),ylim=(-.02,1.02));legend(ax)
            export(fig,f'{scope}_{level}_{kind}',col,f'{label}: '+{'roc':'receiver operating characteristic curves.','precision_recall':'precision-recall curves; Teflon is the positive class.','reliability':'reliability diagram using ten equal-width confidence bins on [0.5, 1]. Empty bins are omitted.'}[kind],f'predictions/{level}_level/*_{scope}.csv')
        fig,aa=figsetup(col,height=3.2);ax=aa[0,0]
        for i,m in enumerate(MODELS):
            r=next(r for r in CI if (r['scope'],r['level'],r['model'])==(scope,level,m));a=float(r['accuracy']);lo=float(r['accuracy_ci_low']);hi=float(r['accuracy_ci_high'])
            ax.errorbar(a,i,xerr=[[max(0,a-lo)],[max(0,hi-a)]],fmt=MK[i],color=C[i],capsize=2,ms=4)
        ax.set(yticks=range(5),yticklabels=NAMES,xlabel='Accuracy (fraction)',xlim=(0,1.04));ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
        export(fig,f'{scope}_{level}_accuracy_intervals',col,f'{label}: accuracy with 95% waveform-group bootstrap intervals (5,000 draws). Empirical intervals can collapse at perfect accuracy; Wilson reference intervals are in the tables.','statistics/confidence_intervals.csv')
        fig,aa=figsetup(col,5 if col=='single_column' else 2,1 if col=='single_column' else 3,height=8.6 if col=='single_column' else 4.7)
        for i,(m,ax) in enumerate(zip(MODELS,aa.flat)):
            r=point[scope,level,m];cm=np.array([[int(r['tn']),int(r['fp'])],[int(r['fn']),int(r['tp'])]])
            ax.imshow(cm,cmap='Blues',vmin=0,vmax=max(cm.max(),1));ax.spines[:].set_visible(False)
            for (a,b),v in np.ndenumerate(cm):ax.text(b,a,str(v),ha='center',va='center',color='white' if v>cm.max()*.55 else 'black',fontsize=8)
            ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Nomex','Teflon'],yticklabels=['Nomex','Teflon'],xlabel='Predicted',ylabel='True',title=NAMES[i])
        for ax in list(aa.flat)[5:]:ax.axis('off')
        export(fig,f'{scope}_{level}_confusion',col,f'{label}: confusion counts at a fixed Teflon probability threshold of 0.5.','tables/pooled_metrics.csv')
    print('Figures:',scope,level,flush=True)

storage=Path(json.loads((B/'plan.json').read_text())['run_storage_root'])
for i,m in enumerate(MODELS+['resnet50_head']):
    for col in ['single_column','double_column']:
        fig,aa=figsetup(col,2 if col=='single_column' else 1,1 if col=='single_column' else 2,height=5.5 if col=='single_column' else 3.2)
        for ax,key in zip(aa.flat,['accuracy','loss']):
            for fold in range(1,6):
                h=json.loads((storage/m/f'cv/fold_{fold}/training_history.json').read_text());x=range(1,len(h[key])+1)
                ax.plot(x,h[key],color=C[fold-1],ls='-',lw=.7,alpha=.65);ax.plot(x,h['val_'+key],color=C[fold-1],ls='--',lw=.9)
            ax.set(xlabel='Epoch',ylabel='Accuracy' if key=='accuracy' else 'Loss')
        handles=[Line2D([],[],color=C[f-1],label=f'Fold {f}') for f in range(1,6)]+[Line2D([],[],color='black',ls='-',label='Training'),Line2D([],[],color='black',ls='--',label='Validation')]
        aa.flat[-1].legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.27),ncol=3,frameon=False,fontsize=7)
        export(fig,m.replace('_corrected','')+'_learning_curves',col,f'{NAMES[i] if i<5 else "ResNet50 head"}: five-fold learning curves. Solid lines show training and dashed lines validation. Loss includes implemented regularization.',f'local training records/{m}/cv/fold_*/training_history.json')
for col in ['single_column','double_column']:
    fig,aa=figsetup(col);ax=aa[0,0]
    for i,m in enumerate(MODELS):
        r=[r for r in read(O/'tables/detail_level_metrics.csv') if r['scope']=='holdout' and r['model']==m]
        ax.plot([int(x['detail']) for x in r],[float(x['accuracy']) for x in r],color=C[i],ls=LS[i],marker=MK[i],ms=3,label=NAMES[i])
    ax.set(xlabel='db2 detail level',ylabel='Holdout image accuracy',xticks=range(1,6),xticklabels=['D1','D2','D3','D4','D5'],ylim=(0,1.03));legend(ax)
    export(fig,'holdout_detail_level_accuracy',col,'Image accuracy by predefined detail level. All five views contribute to waveform aggregation; no view was selected using the holdout.','tables/detail_level_metrics.csv')

plan=json.loads((B/'plan.json').read_text());prep=Path(plan['dataset_preparation'])
prov=read(prep/'image_provenance_manifest.csv')
for col in ['single_column','double_column']:
    fig,aa=figsetup(col,4,5,height=5.7 if col=='single_column' else 6)
    for row,cell in enumerate(['NP','NF','TP','TF']):
        parent=next(r['recording_id'] for r in prov if r['cell']==cell and r['partition']=='development')
        for d in range(1,6):
            r=next(r for r in prov if r['recording_id']==parent and int(r['true_dwt_level'])==d)
            ax=aa[row,d-1];ax.imshow(plt.imread(r['image_path_absolute']));ax.set_xticks([]);ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if row==0:ax.set_title('D'+str(d))
            if d==1:ax.set_ylabel(cell,fontsize=8)
    export(fig,'representative_scalograms',col,'Development scalograms from the first manifest waveform in each source configuration. Rows NP/NF/TP/TF denote Nomex-pointed, Nomex-flat, Teflon-pointed and Teflon-flat. Columns show true D1-D5. Selection used inventory order, not model performance.','local preparation/image_provenance_manifest.csv')
    fig,aa=figsetup(col,2,2,height=4.3 if col=='single_column' else 4.5)
    for row,material in enumerate(['Nomex','Teflon']):
        source=sorted((storage/'small_cnn/cv/fold_1/augmented_samples'/material).glob('*.json'))[0]
        ex=json.loads(source.read_text())
        for a,key,title in [(0,'original_preview','Input'),(1,'augmented_preview','Augmented')]:
            ax=aa[row,a];ax.imshow(plt.imread(ex[key]));ax.axis('off');ax.set_title(material+' / '+title)
    export(fig,'training_augmentation_examples',col,'Actual saved Small CNN fold-1 training examples, selected by manifest filename. Augmentation composes shifts, row/column masking and intensity-dependent pixel perturbation. These are transformed training images, not additional recordings.','local training records/small_cnn/cv/fold_1/augmented_samples')
    fig,aa=figsetup(col,height=7 if col=='single_column' else 4.7);ax=aa[0,0];ax.axis('off')
    boxes=['400 CH1 source files\n54 duplicates + 8 invalid excluded','338 waveform parents\n1.25 GS/s; baseline median subtraction','db2 D1-D5 + Morlet CWT\n1,690 RGB scalograms (224 x 224)','Grouped split\n271 development / 67 holdout parents','Five-fold development + final fitting\n216 train / 55 validation parents','Frozen final checkpoints\n67-parent holdout; fixed averaging']
    for i,text in enumerate(boxes):
        y=.93-i*.17
        ax.text(.5,y,text,transform=ax.transAxes,ha='center',va='center',fontsize=8,bbox=dict(boxstyle='round,pad=.5',facecolor='#eef4f7',edgecolor='#426477',linewidth=.7))
        if i<5:ax.annotate('',xy=(.5,y-.125),xytext=(.5,y-.055),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=.8))
    export(fig,'experimental_workflow',col,'Signal processing and grouped evaluation workflow. All five views stay with their waveform; checkpoint selection uses development validation only.','provenance/preprocessing_config.json; tables/prediction_coverage.csv')

T=O/'manuscript_results_package';T.mkdir(exist_ok=True);labelmap=dict(zip(MODELS,NAMES));tables=[]
for scope,level in itertools.product(['development_oof','holdout'],['image','waveform']):
    rows=[]
    for m in MODELS:
        r=point[scope,level,m];ci=next(x for x in CI if (x['scope'],x['level'],x['model'])==(scope,level,m))
        rows.append({'Model':labelmap[m],'Accuracy (%)':f"{100*float(r['accuracy']):.2f}",'95% CI (%)':f"{100*float(ci['accuracy_ci_low']):.2f}-{100*float(ci['accuracy_ci_high']):.2f}",'Balanced accuracy (%)':f"{100*float(r['balanced_accuracy']):.2f}",'Macro F1':f"{float(r['macro_f1']):.4f}",'ROC-AUC':f"{float(r['roc_auc']):.4f}"})
    name=f'{scope}_{level}_performance';wr(T/(name+'.csv'),rows);tables.append((name,rows))
rows=[{'Model':labelmap[m],'Image AP':f"{float(point['holdout','image',m]['average_precision']):.4f}",'Image Brier':f"{float(point['holdout','image',m]['brier']):.4f}",'Image ECE':f"{float(point['holdout','image',m]['ece_10']):.4f}",'Waveform AP':f"{float(point['holdout','waveform',m]['average_precision']):.4f}",'Waveform Brier':f"{float(point['holdout','waveform',m]['brier']):.4f}",'Waveform ECE':f"{float(point['holdout','waveform',m]['ece_10']):.4f}"} for m in MODELS]
wr(T/'holdout_calibration.csv',rows);tables.append(('holdout_calibration',rows))
text=['# Manuscript tables',''];latex=[]
for index,(name,rows) in enumerate(tables,1):
    fields=list(rows[0]);text += [f'## Table {index}. '+name.replace('_',' '),'','| '+' | '.join(fields)+' |','| '+' | '.join(['---']*len(fields))+' |']+['| '+' | '.join(r.values())+' |' for r in rows]+['']
    esc=lambda x:str(x).replace('%',r'\%').replace('_',r'\_')
    latex += [r'\begin{table*}[t]',r'\centering',r'\caption{'+name.replace('_',' ').capitalize()+r'.}',r'\begin{tabular}{'+'l'+'r'*(len(fields)-1)+'}',r'\hline',' & '.join(map(esc,fields))+r' \\',r'\hline']+[' & '.join(map(esc,r.values()))+r' \\' for r in rows]+[r'\hline',r'\end{tabular}',r'\end{table*}','']
(T/'TABLES.md').write_text('\n'.join(text),encoding='utf-8');(T/'TABLES.tex').write_text('\n'.join(latex),encoding='utf-8')
g=['<!doctype html><html><head><meta charset="utf-8"><title>UHF partial discharge CNN results</title><style>body{font:15px/1.55 Arial;max-width:1150px;margin:30px auto;padding:20px}figure{margin:30px 0;break-inside:avoid}img{max-width:100%;height:auto}figcaption{max-width:850px}a{color:#005b91}</style></head><body><h1>UHF partial discharge CNN results</h1><p>Single-column (3.5 in) and double-column (7.16 in) figures are supplied as vector PDF and 650 dpi PNG.</p><p><a href="RESULTS_AND_DISCUSSION.md">Results and discussion</a> | <a href="METHODOLOGY.md">Methodology</a> | <a href="TABLES.md">Tables</a></p>']
for r in records:g.append(f'<figure><img style="width:{3.5 if r["column"]=="single_column" else 7.16}in" src="../{r["png"]}" alt="{html.escape(r["caption"],quote=True)}"><figcaption>{html.escape(r["caption"])} ({r["column"].replace("_"," ")}) <a href="../{r["pdf"]}">Vector PDF</a></figcaption></figure>')
g.append('</body></html>');(T/'ASSET_GALLERY.html').write_text('\n'.join(g),encoding='utf-8')
wr(O/'provenance/figure_sources.csv',records);dump(O/'quality_review/layout_checks.json',qa)
(T/'FIGURE_CAPTIONS.md').write_text('# Figure captions\n\n'+'\n\n'.join(r['figure']+': '+r['caption'] for r in records if r['column']=='double_column'),encoding='utf-8')
for col in ['single_column','double_column']:
    selected=[r for r in records if r['column']==col]
    for part in range(0,len(selected),12):
        subset=selected[part:part+12];sheet=Image.new('RGB',(1500,540*((len(subset)+2)//3)),'#ddd');d=ImageDraw.Draw(sheet)
        for i,r in enumerate(subset):
            im=Image.open(O/r['png']);im.thumbnail((485,500));x=(i%3)*500+(500-im.width)//2;y=(i//3)*540
            sheet.paste(im,(x,y));d.text(((i%3)*500+5,y+505),r['figure'],fill='black')
        sheet.save(O/f'quality_review/{col}_contact_{part//12+1}.png')
dump(O/'PUBLICATION_STATUS.json',dict(stage='GENERATED_AWAITING_VISUAL_REVIEW',figure_pairs=len(records),clipped=sum(bool(x['clipped_text']) for x in qa),overlap_candidates=sum(len(x['text_overlap_candidates']) for x in qa)))
print('Publication assets generated:',len(records),'PDF/PNG pairs',flush=True)
