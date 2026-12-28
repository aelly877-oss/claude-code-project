import json,wave,numpy as np
from faster_whisper import WhisperModel
M='/root/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf'
m=WhisperModel(M,device='cpu',compute_type='int8',cpu_threads=4)
def rd(p):
    w=wave.open(p); return np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
SR=16000; E=rd('src.wav')
SRC={n:rd(f'/home/user/work/audio/{n}.wav') for n in ['C_174343','B_174238','A_174009']}
segs=json.load(open('segs.json')); fix=json.load(open('fix.json'))
def tx(a):
    r,_=m.transcribe(a,language='ko',condition_on_previous_text=False,beam_size=3)
    return ' '.join(s.text.strip() for s in r)
out=[]
for f in fix:
    i=f['i']; a,b=segs[i],segs[i+1]
    her=E[int((a['ee']-1.6)*SR):int((a['ee']+1.0)*SR)]
    sa=SRC[a['n']]; sb=SRC[b['n']]
    p1=sa[int((a['se']-1.6)*SR):int((a['se']+f['add_end'])*SR)]*a['g']
    p2=sb[int((b['ss']-f['add_start'])*SR):int((b['ss']+1.0)*SR)]*b['g']
    # 끝/시작 따로도 확인
    pe=np.concatenate([p1, sb[int(b['ss']*SR):int((b['ss']+1.0)*SR)]*b['g']])
    ps=np.concatenate([sa[int((a['se']-1.6)*SR):int(a['se']*SR)]*a['g'],p2])
    r=dict(t=round(a['ee'],2),add_end=f['add_end'],add_start=f['add_start'],her=tx(her))
    if f['add_end']: r['end']=tx(pe)
    if f['add_start']: r['start']=tx(ps)
    out.append(r); print(json.dumps(r,ensure_ascii=False),flush=True)
json.dump(out,open('verify.json','w'),ensure_ascii=False,indent=0)
