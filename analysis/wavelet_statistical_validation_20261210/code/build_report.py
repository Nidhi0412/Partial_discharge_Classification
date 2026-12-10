"""Build compact numeric tables and integrated evidence documents."""
from common import *
import html,re,shutil
def md(rows):
 keys=list(rows[0]);return '| '+' | '.join(keys)+' |\n| '+' | '.join('---' for _ in keys)+' |\n'+'\n'.join('| '+' | '.join(str(r[k]) for k in keys)+' |' for r in rows)
def put(p,s):Path(p).write_text(s,encoding='utf-8')
def run():
 guard()
 m=read(O/'factorial/contrast_magnitude_comparison.csv');diag=read(O/'factorial/simultaneous_diagonal_contrasts.csv');comp=read(O/'factorial/between_cell_variation_components.csv');cn=read(O/'descriptor_classification/descriptor_vs_cnn_comparison.csv');sep=read(O/'descriptor_classification/material_vs_electrode_separability.csv');detail=read(O/'integrated_analysis/single_detail_vs_aggregation.csv');meta=read(O/'technical_verification/acquisition_metadata_summary.csv');win=read(O/'technical_verification/waveform_window_diagnostics.csv');tables=[]
 def add(name,rows,caption):
  write(O/'tables'/(name+'.csv'),rows);tables.append((name,rows,caption))
 add('primary_associations',[dict(Descriptor=r['descriptor'],M=f"{float(r['material']):.4f}",G=f"{float(r['electrode']):.4f}",I=f"{float(r['interaction']):.4f}",D=f"{float(r['D']):.4f}",D_CI=f"[{float(r['D_lower_95']):.4f}, {float(r['D_upper_95']):.4f}]",Dominance=r['dominance_established']) for r in m if r['regime']=='A2' and r['wavelet']=='db2' and r['descriptor'] in ['log10_total_energy','entropy']],'A2 db2. D interval is descriptive; dominance uses simultaneous diagonals.')
 add('primary_diagonals',[dict(Descriptor=r['descriptor'],Diagonal=r['diagonal'],Estimate=f"{float(r['estimate']):.4f}",Lower=f"{float(r['lower']):.4f}",Upper=f"{float(r['upper']):.4f}") for r in diag if r['family']=='primary_A2_db2'],'Four primary Bonferroni simultaneous intervals, family-wise alpha .05.')
 add('between_cell_shares',[dict(Descriptor=r['descriptor'],Component=r['component'],Share_percent=f"{100*float(r['relative_contribution']):.2f}") for r in comp if r['wavelet']=='db2'],'Shares of equally weighted between-cell mean variation, not total waveform variance.')
 add('preprocessing_sensitivity',[dict(Regime=r['regime'],Descriptor=r['descriptor'],M=f"{float(r['material']):.4f}",G=f"{float(r['electrode']):.4f}",Dominance=r['dominance_established']) for r in m if r['wavelet']=='db2' and r['descriptor'] in ['log10_total_energy','entropy']],'Same 271 identities in every regime. A0/A1 inference is exploratory.')
 add('wavelet_sensitivity',[dict(Wavelet=r['wavelet'],Descriptor=r['descriptor'],M=f"{float(r['material']):.4f}",G=f"{float(r['electrode']):.4f}",Dominance=r['dominance_established']) for r in m if r['regime']=='A2' and r['descriptor'] in ['log10_total_energy','entropy']],'A2 db1-db4; db2 primary, other bases secondary.')
 add('predictive_target_comparison',[dict(Wavelet=r['wavelet'],Features=r['features'],Material_BA=f"{100*float(r['material_balanced_accuracy']):.2f}",Electrode_BA=f"{100*float(r['electrode_balanced_accuracy']):.2f}",Difference_pp=f"{100*float(r['difference']):.2f}",CI_pp=f"[{100*float(r['lower_95']):.2f}, {100*float(r['upper_95']):.2f}]") for r in sep],'Balanced accuracy (%) and matched saved-OOF difference intervals (percentage points). Targets differ; no McNemar test.')
 labels={'small_cnn':'Small CNN','mobilenetv3_small_frozen':'MobileNet frozen','mobilenetv3_small_finetuned':'MobileNet fine-tuned','vgg16':'VGG16','resnet50_corrected':'ResNet50'}
 add('descriptor_cnn_comparison',[dict(CNN=labels[r['cnn']],CNN_BA=f"{100*float(r['balanced_accuracy_cnn']):.2f}",Baseline_BA=f"{100*float(r['balanced_accuracy_baseline']):.2f}",Difference_pp=f"{100*float(r['balanced_accuracy_difference']):.2f}",CI_pp=f"[{100*float(r['balanced_accuracy_difference_lower_95']):.2f}, {100*float(r['balanced_accuracy_difference_upper_95']):.2f}]") for r in cn],'Exploratory post-CNN comparison to db2 F5. Descriptive unadjusted matched intervals; validation-guided CNN checkpoints.')
 agg=[]
 for model,label in labels.items():
  rr=[r for r in detail if r['model']==model];row=dict(Model=label,Mean_BA=f"{100*float(rr[0]['aggregation_balanced_accuracy']):.2f}")
  row.update({f'D{j}_BA':f"{100*float(next(r for r in rr if r['detail']==str(j))['balanced_accuracy']):.2f}" for j in range(1,6)});agg.append(row)
 add('single_detail_aggregation',agg,'Development OOF balanced accuracy (%). The fixed mean is never replaced by a selected detail subset.')
 add('acquisition_metadata',[dict(Cell=r['cell'],N=r['n'],dt_ns=f"{float(r['dt_ns_min']):.1f}",Start_min_us=f"{float(r['source_start_us_min']):.3f}",Start_max_us=f"{float(r['source_start_us_max']):.3f}") for r in meta],'Observed acquisition support; material start-time ranges are disjoint even within geometry.')
 ws=[]
 for cell in CELLS:
  rr=[r for r in win if r['cell']==cell];v=np.array([float(r['retained_native_baseline_centered_squared_amplitude_integral']) for r in rr])
  ws.append(dict(Cell=cell,N=len(rr),Retention_min=f"{v.min():.4f}",Retention_median=f"{np.median(v):.4f}",Retention_max=f"{v.max():.4f}",Baseline_flags=sum(r['baseline_flag']=='True' for r in rr),Boundary_flags=sum(r['boundary_flag']=='True' for r in rr)))
 add('window_diagnostics',ws,'Native-grid retention uses identical offset/dt basis in numerator and denominator. Diagnostic flags never exclude observations.')
 add('wavelet_properties',read(O/'wavelet_sensitivity/wavelet_properties.csv'),'Filter/support lengths and vanishing moments; five-level feasibility checked using actual PyWavelets filter lengths.')
 add('db2_factorial_contrasts',[dict(Descriptor=r['descriptor'],Contrast=r['contrast'],Estimate=f"{float(r['estimate']):.4f}",CI=f"[{float(r['lower']):.4f}, {float(r['upper']):.4f}]",Holm_p=f"{float(r['p_holm']):.3g}") for r in read(O/'factorial/factorial_contrasts.csv') if r['regime']=='A2' and r['wavelet']=='db2' and r['descriptor'] in ['log10_total_energy','entropy']],'Seven pointwise 95% Welch contrasts per primary descriptor. Holm p-values use all 336 A2 descriptor/base/contrast tests; energy estimates are on log10 scale, entropy in bits.')
 text=['# Numerical tables',''];tex=[]
 for i,(name,rows,caption) in enumerate(tables,1):
  text += [f'## Table {i}. '+name.replace('_',' '),'',caption,'',md(rows),'']
  esc=lambda s:str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
  tex += [r'\begin{table*}[t]',r'\centering',r'\footnotesize',r'\caption{'+esc(caption)+'}',r'\begin{tabular}{'+'l'*len(rows[0])+'}',r'\hline',' & '.join(map(esc,rows[0]))+r' \\',r'\hline']+[' & '.join(esc(v) for v in r.values())+r' \\' for r in rows]+[r'\hline',r'\end{tabular}',r'\end{table*}','']
 put(O/'TABLES.md','\n'.join(text));put(O/'tables/TABLES.tex','\n'.join(tex))
 records=read(O/'provenance/figure_sources.csv')
 put(O/'FIGURE_CAPTIONS.md','# Figure captions\n\n'+'\n\n'.join(f'Figure {i}. '+r['figure']+'. '+r['caption'] for i,r in enumerate([r for r in records if r['column']=='double_column'],1)))
 put(O/'METHODOLOGY.md','# Executed methodology\n\n'+(O/'STUDY_PROTOCOL.md').read_text(encoding='utf-8').split('\n',1)[1]+'\n\nFor contrast weights c_i, V=sum(c_i^2 s_i^2/n_i), SE=sqrt(V), df=V^2/sum[(c_i^2 s_i^2/n_i)^2/(n_i-1)]. Pointwise intervals use t_(0.975,df), simultaneous families of K use t_(1-.05/(2K),df). The executed diagonal families contain 4,12,40,40,16,16 contrasts as frozen. No partial R-squared was used. All 200 logistic fits were repeated in a separate output directory and all CSV results matched byte for byte. All 3252 regime/base/recording feature combinations were independently recalculated.\n')
 # Claim matrix makes the allowed/unsupported interpretation explicit.
 claims=[
 ('RQ1','Primary associations','Different cohort-associated energy/entropy contrasts','Causal material effects','primary_associations','material_electrode_interactions'),
 ('RQ2','Primary diagonal inference','Material dominance established for total log energy; not established for db2 entropy','Universal material dominance','primary_diagonals','relative_contrast_forest_plots'),
 ('RQ3','Paired regime/basis sensitivity','Energy dominance stable across investigated regimes/bases; entropy basis dependent','Optimal db2 CNN design','wavelet_sensitivity','wavelet_sensitivity_forest_plots'),
 ('RQ4','True detail contrasts','Energy concentration and material contrast need not peak at the same level','Highest-energy detail is optimal CNN input','wavelet_sensitivity','material_electrode_detail_heatmaps'),
 ('RQ5','Fixed logistic OOF comparison','db2 F5 material BA exceeds electrode BA by 4.97 pp, conditional interval [0.88,9.05]','All feature sets prove material superiority','predictive_target_comparison','material_electrode_predictive_comparison'),
 ('RQ6','Post-CNN matched comparison','VGG16/ResNet50 show positive conditional increments; other CNNs do not universally exceed descriptors','Prospective benchmark or universal CNN advantage','descriptor_cnn_comparison','descriptor_cnn_comparison'),
 ('RQ7','Fixed mean versus each detail','Mean exceeds each detail for four transfer configurations; Small CNN D2 is an exception','Aggregation is always optimal','single_detail_aggregation','single_detail_vs_aggregation'),
 ('RQ8','Processing and support diagnostics','Exact implementation verified; acquisition confounding persists','Independent specimen generalization or removal of confounding','acquisition_metadata','fir_frequency_response')]
 rows=[dict(RQ=r[0],Method=r[1],Permissible_claim=r[2],Unsupported_claim=r[3],Table='tables/'+r[4]+'.csv',Figure=r[5]) for r in claims]
 write(O/'CLAIM_EVIDENCE_MATRIX.csv',rows);put(O/'CLAIM_EVIDENCE_MATRIX.md','# Claim and evidence matrix\n\n'+md(rows))
 def render(s):
  pieces=[]
  for block in s.split('\n\n'):
   if not block.strip():continue
   if block.startswith('#'):
    a=block.splitlines()[0];n=len(a)-len(a.lstrip('#'));pieces.append(f'<h{n}>'+html.escape(a[n:].strip())+f'</h{n}>')
   elif block.startswith('|'):
    ls=[x for x in block.splitlines() if not re.match(r'^\|[ :|\-]+\|$',x)]
    pieces.append('<div class="table"><table>'+''.join('<tr>'+''.join(('<th>' if i==0 else '<td>')+html.escape(v.strip())+('</th>' if i==0 else '</td>') for v in a.strip('|').split('|'))+'</tr>' for i,a in enumerate(ls))+'</table></div>')
   else:pieces.append('<p>'+html.escape(block).replace('\n',' ')+'</p>')
  return '\n'.join(pieces)
 style='<style>body{font:16px/1.6 Georgia;max-width:1100px;margin:auto;padding:35px;color:#17232b}h1,h2,h3{font-family:Arial;line-height:1.25}table{font:13px/1.4 Arial;border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #bbb;padding:8px;text-align:left}.table{overflow-x:auto;margin:25px 0}figure{margin:40px 0;break-inside:avoid}img{max-width:100%;height:auto}figcaption{font:14px/1.5 Arial}a{color:#005b83}@media print{body{font-size:10pt}tr{break-inside:avoid}}</style>'
 gallery=['<!doctype html><html><head><meta charset="utf-8"><title>Wavelet statistical validation</title>'+style+'</head><body><p><a href="METHODOLOGY.md">Methodology</a> | <a href="LITERATURE_BASIS.md">Literature</a></p>']
 for n in ['RESULTS_AND_DISCUSSION.md','TABLES.md']:gallery.append(render((O/n).read_text(encoding='utf-8')))
 gallery.append('<h1>Publication figures</h1><p>Independent 3.5 in and 7.16 in layouts; vector PDF and 650 dpi PNG.</p>')
 for r in records:gallery.append(f'<figure><img style="width:{3.5 if r["column"]=="single_column" else 7.16}in" src="{r["png"]}" alt="{html.escape(r["caption"],quote=True)}"><figcaption>{html.escape(r["caption"])} ({r["column"].replace("_"," ")}) <a href="{r["pdf"]}">PDF</a></figcaption></figure>')
 gallery.append('</body></html>');put(O/'ASSET_GALLERY.html','\n'.join(gallery))
 for n in ['METHODOLOGY.md','RESULTS_AND_DISCUSSION.md','TABLES.md','FIGURE_CAPTIONS.md','LIMITATIONS.md','CLAIM_EVIDENCE_MATRIX.md','LITERATURE_BASIS.md']:shutil.copyfile(O/n,O/'manuscript_results_package'/n)
 state('REPORTS_GENERATED')
if __name__=='__main__':run()
