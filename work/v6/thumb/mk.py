from PIL import Image,ImageDraw,ImageFont,ImageFilter,ImageEnhance
import numpy as np,sys
src=Image.open('f226.png').convert('RGB')
txt=sys.argv[1]; out=sys.argv[2]
# 얼굴 오른쪽 크게: 원본에서 16:9로 잘라 1280x720
x0,y0,h=0,0,760; w=int(h*16/9)
im=src.crop((x0,y0,x0+w,y0+h)).resize((1280,720),Image.LANCZOS)
im=ImageEnhance.Brightness(im).enhance(0.8)
im=ImageEnhance.Contrast(im).enhance(1.08)
# 아래쪽 어둡게(글자 자리)
a=np.asarray(im).astype(np.float32)
yy=np.linspace(0,1,720)[:,None]
g=np.clip((yy-0.45)/0.55,0,1)**1.3*0.78
xx=np.linspace(0,1,1280)[None,:]
gl=np.clip((0.55-xx)/0.55,0,1)*0.35
k=1-np.clip(g+gl*(1-g),0,0.85)
a=a*k[...,None]
im=Image.fromarray(a.clip(0,255).astype(np.uint8))
F='/root/.fonts/Pretendard-ExtraBold.otf'
size=150
f=ImageFont.truetype(F,size)
while f.getbbox(txt)[2]>1180: size-=4; f=ImageFont.truetype(F,size)
bb=f.getbbox(txt); tw=bb[2]-bb[0]; th=bb[3]-bb[1]
x=(1280-tw)//2-bb[0]; y=720-40-th-bb[1]
sh=Image.new('L',im.size,0); ImageDraw.Draw(sh).text((x,y+4),txt,font=f,fill=255)
sh=sh.filter(ImageFilter.GaussianBlur(10))
im.paste(Image.new('RGB',im.size,(0,0,0)),(0,0),sh.point(lambda v:int(v*0.6)))
d=ImageDraw.Draw(im)
d.text((x,y),txt,font=f,fill=(255,255,255),stroke_width=2,stroke_fill=(0,0,0))
im.save(out,quality=95)
im.resize((320,180),Image.LANCZOS).save(out.replace('.jpg','_320.jpg'),quality=95)
print(size)
