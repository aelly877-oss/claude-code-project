import sys, json, time, wave, numpy as np
from faster_whisper import WhisperModel
model_name, out = sys.argv[1], sys.argv[2]
wavs = sys.argv[3:]
m = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=4)
for w in wavs:
    t=time.time()
    wf=wave.open(w); a=np.frombuffer(wf.readframes(wf.getnframes()),np.int16).astype(np.float32)/32768
    segs, info = m.transcribe(a, language="ko", word_timestamps=True, vad_filter=False, beam_size=5, condition_on_previous_text=False)
    res=[]
    for s in segs:
        res.append({"start":s.start,"end":s.end,"text":s.text,"words":[{"s":x.start,"e":x.end,"w":x.word,"p":x.probability} for x in (s.words or [])]})
        print(f"[{s.start:7.2f}-{s.end:7.2f}] {s.text}", flush=True)
    name=w.split('/')[-1].replace('.wav','')
    json.dump(res, open(f"{out}/{name}.json","w"), ensure_ascii=False, indent=0)
    print("DONE", name, round(time.time()-t), "s", flush=True)
