import json,sys,wave,numpy as np
name=sys.argv[1]
wf=wave.open(f'audio/{name}.wav'); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
sr=16000
segs=json.load(open(f'tr/{name}.json'))
# frame rms 50ms
hop=800; n=len(a)//hop
rms=np.array([np.sqrt(np.mean(a[i*hop:(i+1)*hop]**2)) for i in range(n)])
db=20*np.log10(rms+1e-9)
thr=np.percentile(db,30)+12
print(name,'noise30%',round(np.percentile(db,30),1),'thr',round(thr,1))
prev=0
for s in segs+[{'start':len(a)/sr,'end':len(a)/sr}]:
    g0,g1=prev,s['start']
    if g1-g0>3:
        f=db[int(g0*20):int(g1*20)]
        voiced=(f>thr).sum()/20
        print(f'gap {g0:6.1f}-{g1:6.1f} ({g1-g0:4.1f}s) loud {voiced:4.1f}s')
    prev=s['end']
