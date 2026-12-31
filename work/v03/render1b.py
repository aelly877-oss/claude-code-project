import json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
F={'F1':'F1.mov','F2':'F2.mov','F3':'F3.mov'}
c=json.load(open('edl1.json'))
def job(i):
    k,s,e=c[i]
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-ss',str(s),'-i',F[k],'-t',str(round(e-s,3)+0.2),'-vf','transpose=2,scale=1920:1080:flags=lanczos,setsar=1,fps=30','-frames:v',str(round((e-s)*30)),'-af',f'apad,atrim=0:{round((e-s)*30)/30:.6f}','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-c:a','pcm_s16le','-ar','48000','-ac','1',f'seg1b/{i:03d}.mov'],check=True)
with ThreadPoolExecutor(4) as ex: list(ex.map(job,range(len(c))))
open('seg1b/list.txt','w').write(''.join(f"file '{i:03d}.mov'\n" for i in range(len(c))))
