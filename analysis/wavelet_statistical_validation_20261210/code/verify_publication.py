"""Render every publication PDF and validate its final dimensions and fonts."""
from common import *
import pymupdf as fitz
from PIL import Image,ImageDraw
def run():
 rows=read(O/'provenance/figure_sources.csv');checks=[]
 for col in ['single_column','double_column']:
  selected=[r for r in rows if r['column']==col]
  for start in range(0,len(selected),8):
   subset=selected[start:start+8];sheet=Image.new('RGB',(1400,650*((len(subset)+1)//2)),'#ddd');draw=ImageDraw.Draw(sheet)
   for i,r in enumerate(subset):
    doc=fitz.open(O/r['pdf']);page=doc[0];width=page.rect.width/72;height=page.rect.height/72
    assert abs(width-(3.5 if col=='single_column' else 7.16))<.001 and height<=8.8
    assert all(f[2]!='Type3' and len(doc.extract_font(f[0])[3])>0 for f in page.get_fonts())
    pix=page.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False);im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples);im.thumbnail((680,605))
    x=(i%2)*700+(700-im.width)//2;y=(i//2)*650;sheet.paste(im,(x,y));draw.text(((i%2)*700+8,y+613),r['figure'],fill='black')
    png=Image.open(O/r['png']);dpi=png.info['dpi'];assert min(dpi)>649
    checks.append(dict(pdf=r['pdf'],width_inches=width,height_inches=height,embedded_fonts=True,png_dpi=dpi,rendered=True))
   sheet.save(O/f'provenance/pdf_contact_{col}_{start//8+1}.png')
 dump(O/'provenance/pdf_verification.json',checks)
 print('Rendered and verified',len(checks),'PDFs')
if __name__=='__main__':run()
