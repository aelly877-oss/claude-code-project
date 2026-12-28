import glob,wave,numpy as np,sys
from faster_whisper import WhisperModel
p=glob.glob('/root/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/*')[0]
m=WhisperModel(p,device='cpu',compute_type='int8',cpu_threads=6)
A={}
for spec in sys.argv[1:]:
    f,lo,hi=spec.split(':'); lo=float(lo); hi=float(hi); lang=None
    if f not in A:
        w=wave.open(f'{f}.wav'); A[f]=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
    a=A[f]
    seg=a[int(lo*16000):int(hi*16000)]
    r,_=m.transcribe(seg,language='ko',word_timestamps=True,condition_on_previous_text=False)
    print(f'[{f} {lo}-{hi}]',' '.join(f"{x.word.strip()}@{lo+x.start:.2f}" for y in r for x in y.words))
    n=len(seg)//1600; db=20*np.log10(np.sqrt((seg[:n*1600].reshape(n,1600)**2).mean(1))+1e-9)
    print('   ',''.join('#' if d>-35 else ('+' if d>-48 else '.') for d in db))
