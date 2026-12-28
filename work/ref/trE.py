import json,sys,glob
from faster_whisper import WhisperModel
p=glob.glob('/root/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/*')[0]
m=WhisperModel(p,device='cpu',compute_type='int8',cpu_threads=4)
import wave,numpy as np
w=wave.open('ref.wav');a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
seg,_=m.transcribe(a,language='en',word_timestamps=True,vad_filter=False,condition_on_previous_text=False)
out=[{'start':s.start,'end':s.end,'text':s.text,'words':[{'w':w.word,'s':w.start,'e':w.end} for w in s.words]} for s in seg]
json.dump(out,open('ref.json','w'),ensure_ascii=False); print('TR DONE',len(out))
