# 받아쓰기 단어 → 한 줄 자막 초안 (subs/draft.tsv: start\tend\ttext)
import json,wave,numpy as np,re
d=json.load(open('tr/final4.json'))
words=[w for s in d for w in s['words']]
wf=wave.open('audio/final4.wav'); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
hop=160; db=20*np.log10(np.sqrt((a[:len(a)//hop*hop].reshape(-1,hop)**2).mean(1))+1e-9)
voiced=db>np.percentile(db,20)+12
MAX=20
cues=[];cur=[]
def flush():
    global cur
    if cur: cues.append(cur); cur=[]
for i,w in enumerate(words):
    t=w['w'].strip()
    if cur:
        gap=w['s']-cur[-1]['e']; ln=len(''.join(x['w'] for x in cur).strip())
        if gap>0.35 or ln+len(t)+1>MAX: flush()
    cur.append(w)
    if re.search(r'[.?!]$',t): flush()
flush()
out=[]
for c in cues:
    s,e=c[0]['s'],c[-1]['e']
    k=int(s/0.01)
    # 시작: 실제 소리가 나는 지점으로 (앞으로 최대 0.3초 당김/밀기)
    lo,hi=max(0,k-15),k+30
    on=np.where(voiced[lo:hi])[0]
    if len(on): s=max(s-0.15,(lo+on[0])*0.01)
    k=int(e/0.01); lo,hi=max(0,k-30),k+15
    off=np.where(voiced[lo:hi])[0]
    if len(off): e=(lo+off[-1]+1)*0.01
    out.append([round(s,2),round(e+0.1,2),''.join(x['w'] for x in c).strip()])
for i in range(len(out)-1):
    if out[i][1]>out[i+1][0]-0.02: out[i][1]=round(out[i+1][0]-0.02,2)
    elif out[i+1][0]-out[i][1]<0.3: out[i][1]=round(out[i+1][0]-0.02,2)  # 깜빡임 방지
with open('subs/draft.tsv','w') as f:
    for i,(s,e,t) in enumerate(out): f.write(f"{i}\t{s}\t{e}\t{t}\n")
print(len(out),'cues')
