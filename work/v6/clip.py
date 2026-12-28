import json,wave,numpy as np
def rd(p):
    w=wave.open(p); return np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float64)/32768
H=160
DB={}
for n in ['C_174343','B_174238','A_174009']:
    a=rd(f'/home/user/work/audio/{n}.wav'); a=a[:len(a)//H*H]
    db=20*np.log10(np.sqrt((a.reshape(-1,H)**2).mean(1))+1e-9); DB[n]=(db,np.percentile(db,20))
segs=json.load(open('segs.json'))
tr=json.load(open('tr.json')); words=[w for s in tr for w in s['words']]
def ctx(t):
    ws=[w['w'] for w in words if t-1.2<w['e'] and w['s']<t+0.8]; return ''.join(ws).strip()
out=[]
for i in range(len(segs)-1):
    a,b=segs[i],segs[i+1]
    db,fl=DB[a['n']]; f=int(round(a['se']*100)); thr=fl+7
    lvl=db[max(0,f-3):f].max()
    k=f; quiet=0
    while k<len(db) and k<f+80:
        if db[k]<thr: quiet+=1
        else: quiet=0
        if quiet>=4: break
        k+=1
    miss_end=(k-quiet-f)/100 if lvl>thr else 0
    db2,fl2=DB[b['n']]; g=int(round(b['ss']*100)); thr2=fl2+7
    lv2=db2[g:g+3].max(); k=g; quiet=0
    while k>0 and k>g-60:
        if db2[k-1]<thr2: quiet+=1
        else: quiet=0
        if quiet>=4: break
        k-=1
    miss_start=(g-(k+quiet))/100 if lv2>thr2 else 0
    if miss_end>0.03 or miss_start>0.03:
        out.append(dict(i=i,t=round(a['ee'],2),end=round(miss_end,2),start=round(miss_start,2),lvl=round(lvl-fl,1),ctx=ctx(a['ee'])))
for o in out: print(f"{int(o['t']//60)}:{o['t']%60:05.2f} 끝잘림{o['end']:.2f}s 첫소리{o['start']:.2f}s  ({o['lvl']}dB) | {o['ctx']}")
print(len(out),'of',len(segs)-1)
json.dump(out,open('clips.json','w'),ensure_ascii=False)
