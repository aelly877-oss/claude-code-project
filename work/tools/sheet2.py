import subprocess,sys,os
src,s,e,n,out=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
ims=[]
for k in range(n):
    t=s+(e-s)*k/(n-1); o=f'look/_s{k}.jpg'
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-ss',f'{t:.2f}','-i',f'src/{src}.mp4','-frames:v','1','-vf',
     f"transpose=2,crop=1080:900:420:0,scale=240:-1,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf:text='{t:.1f}':x=4:y=4:fontsize=14:fontcolor=yellow:box=1:boxcolor=black",o],check=True); ims.append(o)
cols=6; rows=(n+cols-1)//cols
args=[];[args.extend(['-i',x]) for x in ims]
lay='|'.join(f'{(k%cols)*240}_{(k//cols)*200}' for k in range(n))
subprocess.run(['ffmpeg','-nostdin','-v','error','-y',*args,'-filter_complex',f'xstack=inputs={n}:layout={lay}:fill=black',out],check=True)
for x in ims: os.remove(x)
