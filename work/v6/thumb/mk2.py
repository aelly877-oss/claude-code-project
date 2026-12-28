from PIL import Image,ImageDraw,ImageFont,ImageFilter,ImageEnhance
import numpy as np,sys
txt,font,out=sys.argv[1],sys.argv[2],sys.argv[3]
im=Image.open('f226.png').convert('RGB').resize((1280,720),Image.LANCZOS)   # 확대 없이 원래 화면 그대로
im=ImageEnhance.Brightness(im).enhance(0.9)
a=np.asarray(im).astype(np.float32)
yy=np.linspace(0,1,720)[:,None]
k=1-np.clip((yy-0.5)/0.5,0,1)**1.4*0.75
im=Image.fromarray((a*k[...,None]).clip(0,255).astype(np.uint8))
size=170; f=ImageFont.truetype(font,size)
while f.getbbox(txt)[2]>1160: size-=4; f=ImageFont.truetype(font,size)
bb=f.getbbox(txt); tw=bb[2]-bb[0]; th=bb[3]-bb[1]
x=(1280-tw)//2-bb[0]; y=720-45-th-bb[1]
sh=Image.new('L',im.size,0); ImageDraw.Draw(sh).text((x,y+4),txt,font=f,fill=255,stroke_width=3)
sh=sh.filter(ImageFilter.GaussianBlur(9))
im.paste(Image.new('RGB',im.size,(0,0,0)),(0,0),sh.point(lambda v:int(v*0.7)))
ImageDraw.Draw(im).text((x,y),txt,font=f,fill=(255,255,255),stroke_width=2,stroke_fill=(0,0,0))
im.save(out,quality=95); print(size)
