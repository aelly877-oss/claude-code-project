# 받아쓰기 단어 → 한 줄 자막 (어절 경계 우선, 최대 MAX자)
import json,wave,numpy as np,re,sys
d=json.load(open('tr/final4.json'))
words=[w for s in d for w in s['words']]
wf=wave.open('audio/final4.wav'); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
hop=160; db=20*np.log10(np.sqrt((a[:len(a)//hop*hop].reshape(-1,hop)**2).mean(1))+1e-9)
voiced=db>np.percentile(db,20)+12
MAX=22
END=re.compile(r'(요|다|죠|까|니다|[.?!,])$')
SOFT=re.compile(r'(는데|고|서|면|면은|니까|지만|는|은|을|를|게|도|에|에서|이|가|해서|거든요)$')
def L(ws): return len(''.join(x['w'] for x in ws).strip())
# 1) 쉼·문장부호 기준으로 구 나누기
phr=[];cur=[]
for w in words:
    if cur and w['s']-cur[-1]['e']>0.35: phr.append(cur);cur=[]
    cur.append(w)
    if re.search(r'[.?!]$',w['w'].strip()): phr.append(cur);cur=[]
if cur: phr.append(cur)
# 2) 긴 구는 자연스러운 어절 경계에서 나눔
cues=[]
def split(p):
    if L(p)<=MAX: cues.append(p); return
    best=None
    for i in range(1,len(p)):
        a,b=p[:i],p[i:]
        if L(a)>MAX: break
        t=a[-1]['w'].strip(); gap=p[i]['s']-a[-1]['e']
        score=abs(L(a)-L(b))*0.15 + (0 if END.search(t) else 1 if SOFT.search(t) else 4) - gap*8
        if L(a)<5 or L(b)<5: score+=6
        if best is None or score<best[0]: best=(score,i)
    i=best[1] if best else 1
    split(p[:i]); split(p[i:])
for p in phr: split(p)
out=[]
for c in cues:
    s,e=c[0]['s'],c[-1]['e']
    k=int(s/0.01); lo,hi=max(0,k-15),k+30
    on=np.where(voiced[lo:hi])[0]
    if len(on): s=max(s-0.15,(lo+on[0])*0.01)
    k=int(e/0.01); lo,hi=max(0,k-30),k+15
    off=np.where(voiced[lo:hi])[0]
    if len(off): e=(lo+off[-1]+1)*0.01
    out.append([round(s,2),round(e+0.1,2),''.join(x['w'] for x in c).strip()])
with open('subs/draft2.tsv','w') as f:
    for i,(s,e,t) in enumerate(out): f.write(f"{i}\t{s}\t{e}\t{t}\n")
print(len(out),'cues')
