import json,subprocess
e=json.load(open('edl_final.json'))
SRC={'C_174343':'../src/C_174343.mp4','B_174238':'../src/B_174238.mp4','A_174009':'../src/A_174009.mp4','HER':'src.mp4'}
cmds=[];meta=[]
for k,x in enumerate(e):
    N=max(1,round((x['se']-x['ss'])*30)); x['N']=N
    pre=max(0,x['ss']-3); off=x['ss']-pre
    vf='transpose=1,' if x['src']!='HER' else ''
    cmds.append(f"ffmpeg -nostdin -v error -y -ss {pre:.3f} -i {SRC[x['src']]} -ss {off:.3f} -frames:v {N} -an -vf \"{vf}fps=30,format=yuv420p\" -c:v libx264 -preset veryfast -crf 16 -g 30 -threads 2 clips/{k:03d}.mp4")
json.dump(e,open('edl_final.json','w'),indent=0)
open('clips.sh','w').write('\n'.join(cmds)+'\n')
print(len(cmds), sum(x['N'] for x in e)/30)
