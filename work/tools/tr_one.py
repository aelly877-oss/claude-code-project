import sys,json,wave,numpy as np
from faster_whisper import WhisperModel
M='/root/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf'
m=WhisperModel(M,device='cpu',compute_type='int8',cpu_threads=8)
wf=wave.open(sys.argv[1]); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
r,_=m.transcribe(a,language='ko',word_timestamps=True,condition_on_previous_text=False,vad_filter=False)
out=[{'start':s.start,'end':s.end,'text':s.text,'words':[{'s':w.start,'e':w.end,'w':w.word,'p':w.probability} for w in s.words]} for s in r]
json.dump(out,open(sys.argv[2],'w'),ensure_ascii=False)
print('done',len(out))
