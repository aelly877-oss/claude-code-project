import json,wave,numpy as np
def rd(p):
    w=wave.open(p); return np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float64)/32768
H=160; NM=['C_174343','B_174238','A_174009']
DB={};W={}
for n in NM:
    a=rd(f'/home/user/work/audio/{n}.wav'); a=a[:len(a)//H*H]
    db=20*np.log10(np.sqrt((a.reshape(-1,H)**2).mean(1))+1e-9); DB[n]=(db,np.percentile(db,20))
    W[n]=[w for s in json.load(open(f'/home/user/work/tr/{n}.json')) for w in s['words']]
segs=json.load(open('segs.json'))
def level(n,t0,t1):
    db,fl=DB[n]; return db[int(t0*100):max(int(t0*100)+1,int(t1*100))].max()-fl
def tail(n,t,cap):
    db,fl=DB[n]; k=int(t*100); q=0; thr=fl+7
    while k<int(cap*100):
        q=q+1 if db[k]<thr else 0
        if q>=3: return (k-2)/100
        k+=1
    return cap
def head(n,t,cap):
    db,fl=DB[n]; k=int(t*100); q=0; thr=fl+7
    while k>int(cap*100):
        q=q+1 if db[k-1]<thr else 0
        if q>=3: return (k+2)/100
        k-=1
    return cap
fix=[]
for i in range(len(segs)-1):
    a,b=segs[i],segs[i+1]
    if 287<a['ee']<300: continue   # 사용자가 가공한 구간: 건드리지 않음
    r={'i':i,'t':a['ee'],'add_end':0,'add_start':0}
    se=a['se']; 
    w=[x for x in W[a['n']] if x['s']<se-0.03 and x['e']>se+0.05]
    if w and level(a['n'],se-0.04,se)>12:
        new=tail(a['n'],se,w[0]['e']+0.15); 
        if new-se>0.03: r['add_end']=round(new-se+0.06,2); r['wend']=w[0]['w']
    ss=b['ss']
    w=[x for x in W[b['n']] if x['s']<ss-0.05 and x['e']>ss+0.03]
    if w and level(b['n'],ss,ss+0.04)>12:
        new=head(b['n'],ss,max(w[0]['s']-0.1,ss-0.5))
        if ss-new>0.03: r['add_start']=round(ss-new+0.03,2); r['wstart']=w[0]['w']
    if r['add_end'] or r['add_start']: fix.append(r)
for r in fix:
    t=r['t']; print(f"{int(t//60)}:{t%60:05.2f}  말끝+{r['add_end']:.2f}s {r.get('wend','')}   첫소리+{r['add_start']:.2f}s {r.get('wstart','')}")
print(len(fix))
json.dump(fix,open('fix.json','w'),ensure_ascii=False)
