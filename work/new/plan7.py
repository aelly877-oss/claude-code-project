import json,wave,numpy as np
exec(open('keep7.py').read())
FILES={'P':'P_173124','Q':'Q_173205','R':'R_173354','S':'T_new'}
D={}
for k,v in FILES.items():
    w=wave.open(v+'.wav'); a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
    n=len(a)//160; db=20*np.log10(np.sqrt((a[:n*160].reshape(n,160)**2).mean(1))+1e-9)
    fl=np.percentile(db,10); thr=fl+15
    v_=db>thr
    # fill short unvoiced gaps (<70ms) and drop blips (<40ms)
    def runs(m):
        r=[];i=0
        while i<len(m):
            j=i
            while j<len(m) and m[j]==m[i]: j+=1
            r.append((m[i],i,j)); i=j
        return r
    for val,i,j in runs(v_):
        if not val and j-i<7: v_[i:j]=True
    for val,i,j in runs(v_):
        if val and j-i<4: v_[i:j]=False
    D[k]=(db,thr,v_)
def chunks_for(k,a,b,sh=False,eh=False):
    db,thr,v=D[k]; A=int(round(a*100)); B=int(round(b*100))
    # start
    if v[A]:
        # contiguous with dropped speech: cut at the quietest frame near A (never move into the dropped word)
        A2=A-12+int(np.argmin(db[A-12:A+8]))
    else:
        i=A
        while i<B and not v[i]: i+=1
        A2=max(A,i-12)
    if sh: A2=A
    # end
    if v[B-1]:
        i=B
        lim=B+50
        while i<lim and v[i]: i+=1
        if i>=lim: i=B-1+int(np.argmin(db[B-1:lim]))
        B2=i+18
        # don't run into next voiced region
        j=i
        while j<B2 and not v[j]: j+=1
        B2=min(B2,j)
    else:
        i=B
        while i>A2 and not v[i-1]: i-=1
        B2=i+18
        j=i
        while j<B2 and not v[j]: j+=1
        B2=min(B2,j)
    if eh: B2=B
    # inner pauses > 0.30s -> cut, keep 0.10 tail / 0.07 head
    out=[];s=A2;i=A2
    while i<B2:
        if not v[i]:
            j=i
            while j<B2 and not v[j]: j+=1
            if j-i>40 and i>A2 and j<B2:
                out.append((s,i+18)); s=j-12
            i=j
        else: i+=1
    out.append((s,B2))
    return [[k,round(x/100,2),round(y/100,2)] for x,y in out if y>x]
res=[]
def real(k,s,e):
    db,thr,v=D[k]; seg=db[int(s*100):int(e*100)]
    return (e-s)>0.35 or seg.max()>thr+20
for it in KEEP:
    k,a,b=it[:3]
    if len(it)>3 and it[3]=='end_hard':
        cs=chunks_for(k,a,b-0.8); cs[-1][2]=b; res+=cs; continue
    if len(it)>3 and it[3]=='hard': res.append([k,a,b]); continue
    o=it[3] if len(it)>3 and isinstance(it[3],dict) else {}
    cs=chunks_for(k,a,b,o.get('sh',False),o.get('eh',False))
    if len(it)>3 and isinstance(it[3],dict) and 'end' in it[3]: cs[-1][2]=it[3]['end']
    res+=cs
res=[r for r in res if real(*r)]
json.dump(res,open('edl7.json','w'))
tot=sum(e-s for _,s,e in res); print(len(res),'chunks',f"{int(tot//60)}:{tot%60:04.1f}")
# boundary check: is the edge silent?
bad=[]
for k,s,e in res:
    db,thr,v=D[k]
    if v[int(s*100)] : bad.append(('start',k,s))
    if v[int(e*100)-1]: bad.append(('end',k,e))
print('voiced edges:',len(bad)); print(bad)
