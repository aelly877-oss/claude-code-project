import sys,json,glob,wave,numpy as np
from faster_whisper import WhisperModel
p=glob.glob('/root/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/*')[0]
m=WhisperModel(p,device='cpu',compute_type='int8',cpu_threads=4)
n=sys.argv[1]
w=wave.open(n+'.wav'); a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
s,_=m.transcribe(a,language='ko',word_timestamps=True,vad_filter=True,condition_on_previous_text=False)
out=[dict(start=x.start,end=x.end,text=x.text,words=[dict(w=y.word,s=y.start,e=y.end) for y in x.words]) for x in s]
json.dump(out,open(n+'.json','w'),ensure_ascii=False); print('DONE',n,len(out))
