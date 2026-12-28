from PIL import Image,ImageDraw,ImageFont,ImageFilter,ImageEnhance
import numpy as np,sys
lines=sys.argv[1].split('/'); font=sys.argv[2]; out=sys.argv[3]
im=Image.open('f226.png').convert('RGB').resize((1280,720),Image.LANCZOS)
im=ImageEnhance.Brightness(im).enhance(0.9)
a=np.asarray(im).astype(np.float32); yy=np.linspace(0,1,720)[:,None]
k=1-np.clip((yy-0.42)/0.58,0,1)**1.3*0.78
im=Image.fromarray((a*k[...,None]).clip(0,255).astype(np.uint8))
size=150; f=ImageFont.truetype(font,size)
while max(f.getbbox(l)[2] for l in lines)>1160: size-=4; f=ImageFont.truetype(font,size)
gap=int(size*0.12); hs=[f.getbbox(l)[3]-f.getbbox(l)[1] for l in lines]
y=720-40-sum(hs)-gap*(len(lines)-1)
sh=Image.new('L',im.size,0); ds=ImageDraw.Draw(sh); pos=[]
for l,h in zip(lines,hs):
    bb=f.getbbox(l); x=(1280-(bb[2]-bb[0]))//2-bb[0]; pos.append((x,y-bb[1],l)); y+=h+gap
for x,yy_,l in pos: ds.text((x,yy_+4),l,font=f,fill=255,stroke_width=3)
sh=sh.filter(ImageFilter.GaussianBlur(9))
im.paste(Image.new('RGB',im.size,(0,0,0)),(0,0),sh.point(lambda v:int(v*0.7)))
d=ImageDraw.Draw(im)
for x,yy_,l in pos: d.text((x,yy_),l,font=f,fill=(255,255,255),stroke_width=2,stroke_fill=(0,0,0))
im.save(out,quality=95); im.resize((320,180),Image.LANCZOS).save(out.replace('.jpg','_320.jpg'),quality=95); print(size)
