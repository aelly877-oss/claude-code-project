import sys,wave,numpy as np
from faster_whisper import WhisperModel
M='/root/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf'
m=WhisperModel(M,device='cpu',compute_type='int8',cpu_threads=4)
for arg in sys.argv[1:]:
    name,s,e=arg.split(':'); s=float(s); e=float(e)
    wf=wave.open(f'audio/{name}.wav'); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
    seg=a[int(s*16000):int(e*16000)]
    for lang in ('ko',None):
        r,_=m.transcribe(seg,language=lang,word_timestamps=False,vad_filter=False,condition_on_previous_text=False)
        print(name,s,e,lang,[(round(x.start+s,1),round(x.end+s,1),x.text) for x in r])
