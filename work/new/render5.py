import json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
F={'P':'P_173124.mp4','Q':'Q_173205.mp4','R':'R_173354.mp4','S':'T_new.mp4'}
c=json.load(open('edl5.json'))
def job(i):
    k,s,e=c[i]
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-ss',str(s),'-i',F[k],'-t',str(round(e-s,3)),'-vf','transpose=2,scale=1920:1080:flags=lanczos,setsar=1,fps=30','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-c:a','pcm_s16le','-ar','48000','-ac','1',f'seg5/{i:03d}.mov'],check=True)
with ThreadPoolExecutor(3) as ex: list(ex.map(job,range(len(c))))
open('seg5/list.txt','w').write(''.join(f"file '{i:03d}.mov'\n" for i in range(len(c))))
