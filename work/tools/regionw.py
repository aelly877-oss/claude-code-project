import sys,wave,numpy as np
from faster_whisper import WhisperModel
M='/root/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf'
m=WhisperModel(M,device='cpu',compute_type='int8',cpu_threads=4)
for arg in sys.argv[1:]:
    name,s,e=arg.split(':'); s=float(s); e=float(e)
    wf=wave.open(f'audio/{name}.wav'); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
    r,_=m.transcribe(a[int(s*16000):int(e*16000)],language='ko',word_timestamps=True,condition_on_previous_text=False)
    print(name, ' '.join(f"{w.word.strip()}@{w.start+s:.2f}-{w.end+s:.2f}" for x in r for w in x.words))
