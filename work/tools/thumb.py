import sys
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops
src, out = sys.argv[1], sys.argv[2]
lines = sys.argv[3].split('/')
W,H=1280,720
S=1.18; fx,fy=870,0          # 얼굴 중심 x (원본), 위쪽 기준
ox=930                        # 결과에서 얼굴 중심 x
im=Image.open(src).convert('RGB')
x0=int(fx-ox/S); crop=im.crop((x0,fy,x0+int(W/S),fy+int(H/S))).resize((W,H),Image.LANCZOS)
# 왼쪽 어둡게 그라데이션
grad=Image.new('L',(W,H))
gp=grad.load()
for x in range(W):
    a=int(255*0.9*max(0,min(1,(820-x)/700))**0.7)
    for y in range(H): gp[x,y]=a
dark=Image.new('RGB',(W,H),(8,8,10))
base=Image.composite(dark,crop,grad)
font=ImageFont.truetype('/root/.fonts/Pretendard-ExtraBold.otf',int(sys.argv[4]) if len(sys.argv)>4 else 150)
mask=Image.new('L',(W,H),0); d=ImageDraw.Draw(mask)
lh=int(font.size*1.12); total=lh*len(lines); y=(H-total)//2-10
X=60
pos=[]
for ln in lines:
    bb=d.textbbox((0,0),ln,font=font); pos.append((ln,y)); y+=lh
for ln,yy in pos: d.text((X,yy),ln,font=font,fill=255)
# 글로우(흰색, 넓게)
glow=mask.filter(ImageFilter.GaussianBlur(22)); glow=glow.point(lambda v:min(255,int(v*1.25)))
glow2=mask.filter(ImageFilter.GaussianBlur(8)).point(lambda v:min(255,int(v*0.9)))
white=Image.new('RGB',(W,H),(255,255,255))
out_im=Image.composite(white,base,glow.point(lambda v:int(v*0.55)))
out_im=Image.composite(white,out_im,glow2.point(lambda v:int(v*0.45)))
# 얇은 검은 외곽선 2px
edge=mask.filter(ImageFilter.MaxFilter(5))
black=Image.new('RGB',(W,H),(0,0,0))
out_im=Image.composite(black,out_im,edge)
out_im=Image.composite(white,out_im,mask)
out_im.save(out,quality=95)
# 폭 확인
for ln,_ in pos:
    bb=ImageDraw.Draw(mask).textbbox((0,0),ln,font=font); print(ln,'width',bb[2]-bb[0],'=',round((bb[2]-bb[0])/W*100),'% of frame')
