"""Publication graphics from the exported experimental tables only."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.lines import Line2D
from scipy.stats import t
import fitz
from PIL import Image,ImageDraw
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'lines.linewidth':1.1})
COL=['#222222','#0072B2','#009E73','#D55E00','#CC79A7'];STYLE=['-','--','-.',':','-'];MARK=['o','s','^','D','v'];MODELS=['small_cnn','mobilenetv3_small_frozen','mobilenetv3_small_finetuned','vgg16','resnet50_corrected'];LABEL=['Small CNN','MobileNet frozen','MobileNet fine-tuned','VGG16','ResNet50'];records=[];qa=[]
def setup(col,rows=1,cols=1,height=3.4):
 f,a=plt.subplots(rows,cols,figsize=(3.5 if col=='single_column' else 7.16,height),layout='constrained',squeeze=False);f.set_constrained_layout_pads(w_pad=.055,h_pad=.055,wspace=.15,hspace=.15);return f,a

def save(fig,name,col,caption,sources):
 fig.canvas.draw()
 for ax in fig.axes:
  for axis,limits in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
   for tick in axis.get_major_ticks():
    if not ax.axison or not min(limits)<=tick.get_loc()<=max(limits):tick.label1.set_visible(False);tick.label2.set_visible(False)
 fig.canvas.draw();renderer=fig.canvas.get_renderer();clipped=[];texts=[]
 for text in fig.findobj(Text):
  if not text.get_visible() or not text.get_text().strip():continue
  b=text.get_window_extent(renderer)
  if b.width==0 or b.height==0:continue
  if b.x0<-.5 or b.y0<-.5 or b.x1>fig.bbox.x1+.5 or b.y1>fig.bbox.y1+.5:clipped.append(text.get_text())
  texts.append((text.get_text(),b))
 overlap=[]
 for i,(s,a) in enumerate(texts):
  for u,b in texts[i+1:]:
   if min(a.x1,b.x1)-max(a.x0,b.x0)>2 and min(a.y1,b.y1)-max(a.y0,b.y0)>2:overlap.append([s,u])
 d=O/'figures'/col;d.mkdir(exist_ok=True);stem=d/name
 fig.savefig(stem.with_suffix('.pdf'));fig.savefig(stem.with_suffix('.png'),dpi=650);plt.close(fig)
 records.append(dict(figure=name,column=col,caption=caption,pdf=stem.with_suffix('.pdf').relative_to(O).as_posix(),png=stem.with_suffix('.png').relative_to(O).as_posix(),sources='; '.join(sources)))
 qa.append(dict(figure=name,column=col,clipped_text=clipped,overlap_candidates=overlap))

def panels(col,height=5.2):return setup(col,2 if col=='single_column' else 1,1 if col=='single_column' else 2,height if col=='single_column' else 3.2)
def legend(ax,ncol=2):ax.legend(loc='upper center',bbox_to_anchor=(.5,-.25),ncol=ncol,frameon=False)
def heat(ax,matrix,xlabels,ylabels,cmap='coolwarm',vmin=None,vmax=None,fmt='.2f'):
 im=ax.imshow(matrix,cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto');ax.set(xticks=range(len(xlabels)),xticklabels=xlabels,yticks=range(len(ylabels)),yticklabels=ylabels)
 for (i,j),v in np.ndenumerate(matrix):
  rgb=im.cmap(im.norm(v))[:3];luminance=np.dot(rgb,[.2126,.7152,.0722]);ax.text(j,i,format(v,fmt),ha='center',va='center',fontsize=7,color='white' if luminance<.45 else 'black')
 return im

def run():
 guard();des=read(O/'factorial/factorial_descriptive_statistics.csv');con=read(O/'factorial/factorial_contrasts.csv');mag=read(O/'factorial/contrast_magnitude_comparison.csv');pool=read(O/'descriptor_classification/descriptor_pooled_metrics.csv');sep=read(O/'descriptor_classification/material_vs_electrode_separability.csv');cnn=read(O/'descriptor_classification/descriptor_vs_cnn_comparison.csv');data=read(O/'features/recording_features_cnn_aligned.csv');arr=np.load(O/'features/development_waveforms.npz')
 for col in ['single_column','double_column']:
  # Paired waveform traces, with actual physical timestamps for each regime.
  fig,aa=setup(col,4 if col=='single_column' else 2,1 if col=='single_column' else 2,height=7.4 if col=='single_column' else 5.0)
  for ax,cell in zip(aa.flat,CELLS):
   p=next(r for r in DEV if r['cell']==cell);k=p['recording_id'];dt=float(p['dt_seconds']);start=float(p['source_start_s']);a0=arr['A0_'+k];a1=arr['A1_'+k];a2=arr['A2_'+k];fulln=len(a0)//int(p['downsample_factor']);mid=(fulln-5000)//2
   for i,(label,x,time) in enumerate([('A0',a0,start+np.arange(len(a0))*dt),('A1',a1,start+(mid+np.arange(5000))*8e-10),('A2',a2,-1.5e-6+np.arange(4375)*8e-10)]):ax.plot(time*1e6,x,color=COL[i],ls=STYLE[i],label=label,lw=.7)
   ax.set(xlabel='Time (us)',ylabel='CH1 (V)',title=cell);ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2))
  legend(list(aa.flat)[-1],3);save(fig,'representative_waveform_comparison',col,'One development waveform per cell selected by recording-ID order. A0 native samples, A1 polyphase/middle-5000 window and A2 fixed physical window/median preparation are paired views; no independent-cohort interpretation.',['features/preprocessing_regime_comparison.csv','features/development_waveforms.npz'])
  fig,aa=panels(col)
  for ax,feature in zip(aa.flat,['log10_total_energy','entropy']):
   for i,(electrode,cells) in enumerate([('Pointed',['NP','TP']),('Flat',['NF','TF'])]):
    rr=[next(r for r in des if r['regime']=='A2' and r['wavelet']=='db2' and r['descriptor']==feature and r['cell']==c) for c in cells];mean=[float(r['mean']) for r in rr];err=[t.ppf(.975,int(r['n'])-1)*float(r['sd'])/np.sqrt(int(r['n'])) for r in rr]
    ax.errorbar([0,1],mean,yerr=err,marker=MARK[i],ls=STYLE[i],color=COL[i],capsize=2,label=electrode)
   ax.set(xticks=[0,1],xticklabels=['Nomex','Teflon'],ylabel='Mean log10 energy (V^2)' if feature.startswith('log10') else 'Mean entropy (bits)');legend(ax)
  save(fig,'material_electrode_interactions',col,'A2 db2 equally weighted cell means. Error bars are pointwise cell-mean 95% t intervals. They do not replace the simultaneous diagonal dominance test.',['factorial/factorial_descriptive_statistics.csv'])
  fig,aa=panels(col)
  for ax,f in zip(aa.flat,['log10_total_energy','entropy']):
   rr=[next(r for r in mag if r['regime']=='A2' and r['wavelet']==w and r['descriptor']==f) for w in WAVES];x=np.array([float(r['D']) for r in rr]);lo=np.array([float(r['D_lower_95']) for r in rr]);hi=np.array([float(r['D_upper_95']) for r in rr]);ax.errorbar(x,range(4),xerr=np.maximum(0,np.vstack([x-lo,hi-x])),fmt='o',color=COL[1],capsize=3);ax.axvline(0,color='.5',ls=':',lw=.7);ax.set(yticks=range(4),yticklabels=WAVES,xlabel='|M| - |G| (log10 energy)' if f.startswith('log10') else '|M| - |G| (bits)');ax.invert_yaxis()
  save(fig,'relative_contrast_forest_plots',col,'Observed difference in marginal association magnitudes under A2. Intervals are descriptive matched cell-stratified bootstrap intervals; the nonregular absolute-value statistic is not the primary significance criterion.',['factorial/contrast_magnitude_comparison.csv'])
  fig,aa=panels(col)
  for ax,f in zip(aa.flat,['log10_total_energy','entropy']):
   rr=[r for r in con if r['regime']=='A2' and r['descriptor']==f];mat=np.array([[float(next(r for r in rr if r['wavelet']==w and r['contrast']==k)['estimate']) for k in ['material','electrode','interaction']] for w in WAVES]);v=np.max(np.abs(mat));heat(ax,mat,['M','G','I'],WAVES,vmin=-v,vmax=v);ax.set_xlabel('Log10 energy contrast' if f.startswith('log10') else 'Entropy contrast (bits)')
  save(fig,'material_electrode_effect_heatmaps',col,'Signed equally weighted material, electrode and interaction contrasts. Each panel uses its own symmetric color scale; cell values retain descriptor units.',['factorial/factorial_contrasts.csv'])
  fig,aa=panels(col,height=6)
  for ax,f in zip(aa.flat,['log10_total_energy','entropy']):
   for i,regime in enumerate(['A0','A1','A2']):
    rr=[next(r for r in con if r['regime']==regime and r['wavelet']==w and r['descriptor']==f and r['contrast']=='material') for w in WAVES];x=np.array([float(r['estimate']) for r in rr]);lo=np.array([float(r['lower']) for r in rr]);hi=np.array([float(r['upper']) for r in rr]);ax.errorbar(x,np.arange(4)+(i-1)*.15,xerr=np.vstack([x-lo,hi-x]),fmt=MARK[i],color=COL[i],capsize=2,label=regime)
   ax.set(yticks=range(4),yticklabels=WAVES,xlabel='Material contrast (log10 energy)' if f.startswith('log10') else 'Material contrast (bits)');ax.invert_yaxis();legend(ax,3)
  save(fig,'wavelet_sensitivity_forest_plots',col,'Material-associated contrasts with pointwise Welch 95% intervals for matched development identities under three preprocessing regimes. They are correlated analyses, not independent replications.',['factorial/factorial_contrasts.csv','wavelet_sensitivity/paired_sensitivity.csv'])
  fig,aa=panels(col)
  for ax,kind in zip(aa.flat,['log10_E_D','p_D']):
   values=[[float(r[kind+str(j)]) for r in data if r['wavelet']=='db2'] for j in range(1,6)];ax.boxplot(values,showfliers=False,widths=.5);ax.set(xticks=range(1,6),xticklabels=['D1','D2','D3','D4','D5'],xlabel='True detail level',ylabel='Log10 coefficient energy' if kind.startswith('log') else 'Relative energy')
  save(fig,'detail_level_energy_distributions',col,'A2 db2 detail energy distributions over 271 development waveforms; boxes show median and quartiles, whiskers use 1.5 IQR, outliers remain in all numerical analyses. Relative proportions sum to one.',['features/recording_features_cnn_aligned.csv'])
  fig,aa=panels(col)
  for ax,k in zip(aa.flat,['material','electrode']):
   matrix=np.array([[float(next(r for r in con if r['regime']=='A2' and r['wavelet']==w and r['descriptor']==f'log10_E_D{j}' and r['contrast']==k)['estimate']) for j in range(1,6)] for w in WAVES]);v=np.abs(matrix).max();heat(ax,matrix,['D1','D2','D3','D4','D5'],WAVES,vmin=-v,vmax=v);ax.set_xlabel(k.title()+' log10 energy contrast')
  save(fig,'material_electrode_detail_heatmaps',col,'True detail log-energy contrasts across db1-db4. Numerals show signed contrast estimates; multiplicity-controlled inference is provided separately.',['wavelet_sensitivity/wavelet_sensitivity_contrasts.csv'])
  fig,aa=panels(col)
  for ax,target in zip(aa.flat,['material','electrode']):
   matrix=np.array([[float(next(r for r in pool if r['wavelet']==w and r['features']==f and r['target']==target)['balanced_accuracy']) for f in ['F1','F2','F3','F4','F5']] for w in WAVES]);heat(ax,matrix,['F1','F2','F3','F4','F5'],WAVES,cmap='Blues',vmin=.5,vmax=1);ax.set_xlabel(target.title()+' balanced accuracy')
  save(fig,'wavelet_feature_performance_heatmap',col,'Pooled development OOF balanced accuracy for every predefined wavelet/feature configuration and both targets. Values do not select a new primary basis or feature set.',['descriptor_classification/descriptor_pooled_metrics.csv'])
  fig,aa=panels(col,height=5.7)
  for ax,target in zip(aa.flat,['material','electrode']):
   r=next(r for r in pool if r['wavelet']=='db2' and r['features']=='F5' and r['target']==target);matrix=np.array([[int(r['tn']),int(r['fp'])],[int(r['fn']),int(r['tp'])]]);heat(ax,matrix,['Nomex','Teflon'] if target=='material' else ['Flat','Pointed'],['Nomex','Teflon'] if target=='material' else ['Flat','Pointed'],cmap='Blues',vmin=0,vmax=271,fmt='.0f');ax.set(xlabel='Predicted '+target,ylabel='True '+target)
  save(fig,'descriptor_classifier_confusion_matrices',col,'Fixed db2 F5 logistic OOF confusion counts for material and electrode targets. Full 40-configuration confusion counts remain in the pooled metric table.',['descriptor_classification/descriptor_pooled_metrics.csv'])
  fig,aa=setup(col,height=4);ax=aa[0,0]
  for i,w in enumerate(WAVES):
   rr=[next(r for r in sep if r['wavelet']==w and r['features']==f) for f in ['F1','F2','F3','F4','F5']];x=np.array([float(r['difference']) for r in rr]);lo=np.array([float(r['lower_95']) for r in rr]);hi=np.array([float(r['upper_95']) for r in rr]);ax.errorbar(np.arange(5)+(i-1.5)*.12,x,yerr=np.maximum(0,np.vstack([x-lo,hi-x])),fmt=MARK[i],color=COL[i],capsize=2,label=w)
  ax.axhline(0,color='.4',ls=':');ax.set(xticks=range(5),xticklabels=['F1','F2','F3','F4','F5'],ylabel='Material - electrode balanced accuracy');legend(ax,2)
  save(fig,'material_electrode_predictive_comparison',col,'Matched cell-stratified bootstrap intervals for differences in balanced accuracy between two distinct prediction targets. Conditional on saved OOF predictions; no cross-target McNemar test.',['descriptor_classification/material_vs_electrode_separability.csv'])
  fig,aa=setup(col,height=3.5);ax=aa[0,0];x=np.array([float(r['balanced_accuracy_difference']) for r in cnn]);lo=np.array([float(r['balanced_accuracy_difference_lower_95']) for r in cnn]);hi=np.array([float(r['balanced_accuracy_difference_upper_95']) for r in cnn]);ax.errorbar(x,range(5),xerr=np.maximum(0,np.vstack([x-lo,hi-x])),fmt='o',color=COL[1],capsize=3);ax.axvline(0,ls=':',color='.4');ax.set(yticks=range(5),yticklabels=LABEL,xlabel='CNN - descriptor balanced accuracy');ax.invert_yaxis()
  save(fig,'descriptor_cnn_comparison',col,'Exploratory post-CNN comparison against fixed db2 F5 material logistic regression. Matched bootstrap difference intervals are descriptive; CNN checkpoints were selected using development validation.',['descriptor_classification/descriptor_vs_cnn_comparison.csv'])
  response=read(O/'technical_verification/fir_response.csv');freq=np.array([float(r['frequency_hz'])/1e6 for r in response]);db=np.array([float(r['magnitude_db']) for r in response]);phase=np.array([float(r['unwrapped_phase_rad']) for r in response]);fig,aa=panels(col)
  aa.flat[0].plot(freq,db,color=COL[1]);aa.flat[0].axvline(625,color='.4',ls=':');aa.flat[0].set(xlabel='Source-grid frequency (MHz)',ylabel='FIR magnitude (dB)',ylim=(-140,5));aa.flat[1].plot(freq,phase,color=COL[1]);aa.flat[1].set(xlabel='Source-grid frequency (MHz)',ylabel='Unwrapped phase (rad)')
  save(fig,'fir_frequency_response',col,'Measured response of the exact 81-tap Kaiser FIR at source rate 2.5 GS/s. The 625 MHz firwin cutoff is a half-amplitude point, not a flat-passband edge. Linear delay is 40 source samples; resample_poly centers the filter.',['technical_verification/fir_response.csv','technical_verification/fir_coefficients.csv'])
  fig,aa=panels(col)
  joined=read(O/'integrated_analysis/integrated_waveform_analysis.csv')
  for ax,descriptor in zip(aa.flat,['log10_total_energy','entropy']):
   rr=[r for r in joined if r['wavelet']=='db2' and r['model']=='vgg16']
   for i,cell in enumerate(CELLS):
    subset=[r for r in rr if ('N' if r['material']=='Nomex' else 'T')+('P' if r['electrode']=='Pointed' else 'F')==cell];ax.scatter([float(r[descriptor]) for r in subset],[float(r['cnn_aggregate']) for r in subset],s=10,marker=MARK[i],color=COL[i],alpha=.7,label=cell)
   ax.set(xlabel='Log10 total detail energy' if descriptor.startswith('log') else 'Shannon entropy (bits)',ylabel='VGG16 OOF Teflon probability',ylim=(-.02,1.02));legend(ax)
  save(fig,'statistical_cnn_relationships',col,'Recording-level descriptors and existing VGG16 development OOF probabilities. Descriptive associations mix material/acquisition differences and are not explanations of learned CNN features.',['integrated_analysis/integrated_waveform_analysis.csv'])
  rr=read(O/'integrated_analysis/single_detail_vs_aggregation.csv');fig,aa=setup(col,height=3.8);ax=aa[0,0]
  for i,model in enumerate(MODELS):
   r=[x for x in rr if x['model']==model];ax.plot(range(1,6),[float(x['balanced_accuracy']) for x in r],color=COL[i],ls=STYLE[i],marker=MARK[i],ms=3,label=LABEL[i]);ax.scatter([6],[float(r[0]['aggregation_balanced_accuracy'])],marker=MARK[i],color=COL[i],s=16)
  ax.set(xticks=range(1,7),xticklabels=['D1','D2','D3','D4','D5','Mean'],ylabel='Development OOF balanced accuracy',ylim=(0,1.03));legend(ax)
  save(fig,'single_detail_vs_aggregation',col,'Each true detail prediction versus the fixed all-five arithmetic mean. The mean is a separate endpoint, not a sixth input scale; no detail subset is selected.',['integrated_analysis/single_detail_vs_aggregation.csv'])
 write(O/'provenance/figure_sources.csv',records);dump(O/'provenance/figure_layout_checks.json',qa)
 print('Generated',len(records),'PDF/PNG pairs; clipping',sum(bool(r['clipped_text']) for r in qa),'overlaps',sum(len(r['overlap_candidates']) for r in qa),flush=True)
if __name__=='__main__':run()
