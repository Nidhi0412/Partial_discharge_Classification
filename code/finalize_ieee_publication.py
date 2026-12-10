"""Validate and package publication assets, including PDF rendering."""
from pathlib import Path
import json,csv,hashlib,re
import fitz
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parents[1]
B=R/'analysis/cnn_db2_D1_D5_final/phase2_20261209_04'
O=B/'ieee_publication_20261210'
T=O/'manuscript_results_package'
# Reuse only plot helpers, without executing the figure-generation loops.
s=(R/'code/build_ieee_publication.py').read_text(encoding='utf-8')
ns={'__file__':str(R/'code/build_ieee_publication.py')}
exec(compile(s.split('\nfor scope,level in itertools.product')[0],'<plot helpers>','exec'),ns)
ns['records']=list(csv.DictReader((O/'provenance/figure_sources.csv').open()))
ns['qa']=json.loads((O/'quality_review/layout_checks.json').read_text())
for filename in ['development_oof_image_performance','development_oof_waveform_performance','holdout_image_performance','holdout_waveform_performance','holdout_calibration']:
    rows=ns['read'](T/(filename+'.csv'))
    for col in ['single_column','double_column']:
        fields=list(rows[0]) if col=='double_column' else list(rows[0])[:3]
        fig,aa=ns['figsetup'](col,height=2.1);ax=aa[0,0];ax.axis('off')
        names={'Accuracy (%)':'Accuracy\n(%)','95% CI (%)':'95% CI\n(%)','Balanced accuracy (%)':'Balanced\naccuracy (%)','Macro F1':'Macro\nF1','ROC-AUC':'ROC-\nAUC'}
        labels=[names.get(x,x.replace('Image ','Image\n').replace('Waveform ','Waveform\n')) for x in fields]
        values=[[r[k] for k in fields] for r in rows]
        widths=([.46,.22,.32] if len(fields)==3 else [.25]+[.75/(len(fields)-1)]*(len(fields)-1))
        table=ax.table(cellText=values,colLabels=labels,cellLoc='center',colWidths=widths,loc='center')
        table.auto_set_font_size(False);table.set_fontsize(7)
        for (i,j),cell in table.get_celld().items():
            cell.set_height(.18 if i==0 else .13);cell.set_edgecolor('#bbb');cell.set_linewidth(.35)
            if i==0:cell.set_facecolor('#edf3f6')
            if j==0:cell.get_text().set_ha('left')
        ns['export'](fig,'table_'+filename,col,'Numerical summary: '+filename.replace('_',' ')+'. The single-column view contains a subset of the full editable table.',str((T/(filename+'.csv')).relative_to(O)))
ns['wr'](O/'provenance/figure_sources.csv',ns['records']);ns['dump'](O/'quality_review/layout_checks.json',ns['qa'])
# Add table previews to the browsable gallery.
g=(T/'ASSET_GALLERY.html').read_text(encoding='utf-8').replace('</body></html>','')
for r in ns['records']:
    if not r['figure'].startswith('table_'):continue
    g+=f'<figure><img style="width:{3.5 if r["column"]=="single_column" else 7.16}in" src="../{r["png"]}"><figcaption>{r["caption"]} <a href="../{r["pdf"]}">PDF</a></figcaption></figure>'
(T/'ASSET_GALLERY.html').write_text(g+'</body></html>',encoding='utf-8')
# Render every PDF, verify physical sizes and embedded fonts, and make review sheets.
checks=[]
for col in ['single_column','double_column']:
    rows=[r for r in ns['records'] if r['column']==col]
    for part in range(0,len(rows),12):
        subset=rows[part:part+12];sheet=Image.new('RGB',(1500,560*((len(subset)+2)//3)),'#ddd');d=ImageDraw.Draw(sheet)
        for i,r in enumerate(subset):
            doc=fitz.open(O/r['pdf']);page=doc[0];expected=3.5 if col=='single_column' else 7.16
            assert abs(page.rect.width/72-expected)<.001
            assert page.rect.height/72<=8.8
            assert all(f[2] not in ['Type3'] and len(doc.extract_font(f[0])[3])>0 for f in page.get_fonts())
            pix=page.get_pixmap(matrix=fitz.Matrix(1.6,1.6),alpha=False)
            im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples);im.thumbnail((485,520))
            x=(i%3)*500+(500-im.width)//2;y=(i//3)*560;sheet.paste(im,(x,y));d.text(((i%3)*500+5,y+525),r['figure'],fill='black')
            png=Image.open(O/r['png']);dpi=png.info.get('dpi',(0,0));assert min(dpi)>649
            text=page.get_text();assert not re.search(r'\b(corrected|revised)\b',text,re.I)
            checks.append(dict(pdf=r['pdf'],width_inches=page.rect.width/72,height_inches=page.rect.height/72,embedded_fonts=True,png_dpi=list(dpi),pdf_rendered=True))
        sheet.save(O/f'quality_review/pdf_{col}_{part//12+1}.png')
(O/'quality_review/pdf_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print('PDFs rendered and dimensions/fonts/resolution checked:',len(checks))
