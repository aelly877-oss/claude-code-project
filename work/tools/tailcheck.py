import json,wave,numpy as np,sys
plan=json.load(open(sys.argv[1] if len(sys.argv)>1 else 'plan.json'))
order=['C_174343','B_174238','A_174009']
off=0; bad=[]
for name in order:
    wf=wave.open(f'audio/{name}.wav'); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
    hop=160; n=len(a)//hop  # 10ms
    db=20*np.log10(np.sqrt((a[:n*hop].reshape(n,hop)**2).mean(1))+1e-9)
    floor=np.percentile(db,20)
    for s,e in plan[name]:
        k=int(e/0.01)
        last=db[max(0,k-3):k].mean()          # level of the last 30ms we keep
        after=db[k:k+4].mean()                 # what follows in the source
        if last>floor+14 and after>floor+10:    # still sounding at the cut and source continues → abrupt
            bad.append((off+ (e-plan[name][0][0]) if False else None, name, round(e,2), round(last-floor), round(after-floor)))
    # output time
    acc=off
    for s,e in plan[name]: acc+=e-s
    off=acc
# compute output times
res=[];off=0
for name in order:
    acc=off
    for s,e in plan[name]:
        acc+=e-s
        for b in bad:
            if b[1]==name and abs(b[2]-e)<1e-6: res.append((acc,name,e,b[3],b[4]))
    off=acc
for t,name,e,l,af in res: print(f"{int(t//60)}:{t%60:04.1f} {name} src{e:.2f} last+{l}dB next+{af}dB")
print('abrupt ends:',len(res),'of',sum(len(v) for v in plan.values()))
