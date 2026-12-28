import json,numpy as np,subprocess,sys
from faster_whisper import WhisperModel
m=WhisperModel('/root/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf',device='cpu',compute_type='int8',cpu_threads=4)
import os; plan=json.load(open(os.environ.get('PLAN','plan.json')))
pts=[(a.split(':')[0],float(a.split(':')[1])) for a in sys.argv[1:]]
M={'C':'C_174343','B':'B_174238','A':'A_174009','D':'D_first'}
for k,src in pts:
    name=M[k]; acc=0; o=None
    for s,e in plan[name]:
        if abs(e-src)<0.05: o=acc+(e-s); break
        acc+=e-s
    if o is None: print(k,src,'not a span end'); continue
    a=subprocess.run(['ffmpeg','-nostdin','-v','error','-ss',str(max(0,o-2.5)),'-t','4.5','-i',f'out/{name}.cut.wav','-ac','1','-ar','16000','-f','s16le','-'],capture_output=True).stdout
    x=np.frombuffer(a,np.int16).astype(np.float32)/32768
    segs,_=m.transcribe(x,language='ko',word_timestamps=True,condition_on_previous_text=False)
    cut=min(2.5,o)
    words=[(w.word.strip(),w.start) for s in segs for w in s.words]
    txt=''; put=False
    for w,st in words:
        if not put and st>=cut-0.08: txt+=' ‖'; put=True
        txt+=' '+w
    print(f"{k} {src:7.2f}:{txt}")
