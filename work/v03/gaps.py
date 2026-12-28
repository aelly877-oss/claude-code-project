import json,glob,wave,numpy as np
from faster_whisper import WhisperModel
p=glob.glob('/root/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/*')[0]
m=WhisperModel(p,device='cpu',compute_type='int8',cpu_threads=6)
for i in (1,2,3):
    T=json.load(open(f'F{i}.json'))
    w=wave.open(f'F{i}.wav'); a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
    dur=len(a)/16000; prev=0
    G=[]
    for s in T+[dict(start=dur,end=dur)]:
        if s['start']-prev>3: G.append((prev,s['start']))
        prev=s['end']
    for lo,hi in G:
        seg=a[int(lo*16000):int(hi*16000)]
        r,_=m.transcribe(seg,language=None,condition_on_previous_text=False)
        txt=' '.join(x.text.strip() for x in r)
        db=20*np.log10(np.sqrt((seg**2).mean())+1e-9)
        print(f'F{i} {lo:.1f}-{hi:.1f} ({db:.0f}dB) {txt}')
