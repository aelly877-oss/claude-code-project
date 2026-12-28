import json,wave,numpy as np
def rd(p):
    w=wave.open(p); return np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float64)/32768
SR=16000; H=160
E=rd('src.wav')
SRC={n:rd(f'/home/user/work/audio/{n}.wav') for n in ['C_174343','B_174238','A_174009']}
runs=json.load(open('runs.json')); cuts=np.array(json.load(open('cuts.json')))
# 1) 오프셋 정밀화 (16k, ±3ms)
for r in runs:
    S=SRC[r['n']]; t=(r['t0']+r['t1']+0.6)/2; L=int(0.5*SR)
    a=int(t*SR)-L//2; e=E[a:a+L]; best=(-9,0)
    for d in range(-60,61):
        b=a+int(round(r['off']*SR))+d
        if b<0 or b+L>len(S): continue
        s=S[b:b+L]; c=(e@s)/(np.linalg.norm(e)*np.linalg.norm(s)+1e-9)
        if c>best[0]: best=(c,d)
    r['offs']=int(round(r['off']*SR))+best[1]; r['c']=best[0]
    s=S[a+r['offs']:a+r['offs']+L]; r['g']=(e@s)/(s@s+1e-12)
def fm(r,f):
    """프레임 f(10ms)에서 run r 일치도: 1=일치, 0=불일치, None=무음"""
    a=f*H-H; b=f*H+2*H
    if a<0 or b>len(E): return 0
    e=E[a:b]; S=SRC[r['n']]; sa=a+r['offs']
    if sa<0 or sa+(b-a)>len(S): return 0
    s=S[sa:sa+(b-a)]*r['g']
    if np.sqrt((e**2).mean())<0.002: return None
    return max(0,1-np.linalg.norm(e-s)/(np.linalg.norm(e)+1e-9))
nf=len(E)//H
bounds=[0]
for i in range(len(runs)-1):
    r,q=runs[i],runs[i+1]
    f0=int(r['t1']*100)+30; f1=int((q['t0']+0.3)*100)
    f0=max(f0,bounds[-1]+1)
    if f1<=f0: f1=f0+1
    ci=[];cj=[]
    for f in range(f0,f1+1):
        mi=fm(r,f); mj=fm(q,f)
        ci.append(0.5 if mi is None else 1-mi); cj.append(0.5 if mj is None else 1-mj)
    ci=np.array(ci); cj=np.array(cj)
    tot=[ci[:k].sum()+cj[k:].sum() for k in range(len(ci)+1)]
    m=min(tot); ks=[k for k,v in enumerate(tot) if v<=m+0.05]
    lo,hi=f0+ks[0],f0+ks[-1]
    vc=[c for c in cuts if lo/100-0.02<=c<=hi/100+0.02]
    sw=vc[0] if vc else (lo+hi)/200
    bounds.append(sw)
bounds.append(len(E)/SR)
segs=[]
for i,r in enumerate(runs):
    s,e=bounds[i],bounds[i+1]
    segs.append(dict(n=r['n'],es=s,ee=e,ss=s+r['offs']/SR,se=e+r['offs']/SR,c=r['c'],g=r['g']))
json.dump(segs,open('segs.json','w'),indent=0)
print(len(segs), 'min corr',min(x['c'] for x in segs))
for x in segs:
    if x['c']<0.8: print('lowc',round(x['es'],2),x['n'],round(x['c'],2))
