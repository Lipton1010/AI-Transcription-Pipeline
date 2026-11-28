import argparse, base64, urllib.error, collections, io, json, pathlib, re, subprocess, time, urllib.request, wave
import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

from session_roster import handles_for_session
from preflight_check import check_ffmpeg_on_path, check_decode, check_cuda
ROOT=OUT=RAW=None
SESSION=None
REPO=pathlib.Path(r'D:\AI_Transcription')
CFG=json.loads((REPO/'config'/'campaign.json').read_text(encoding='utf-8-sig'))
SR=16000
MODEL='ibm/granite5-speech:2b'
GC=''
EE='http://127.0.0.1:11434/api/'
FF=CFG['paths']['ffmpeg']
def write_wav(path, a):
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,SR,0,'NONE','not compressed'))
        f.writeframes(a)
def prep():
    wav=ROOT/'wav'; wav.mkdir(exist_ok=True)
    clips=ROOT/'clips'; clips.mkdir(exist_ok=True)
    rows=[]
    files=sorted(RAW.glob('*.flac'))
    handles=handles_for_session(CFG,SESSION)
    known=[]
    for f in files:
        parts=f.stem.split('-',1)
        if len(parts)!=2 or parts[1].lower() not in handles:
            raise ValueError(f'Unknown Craig handle: {f.name}')
        known.append((f,parts[1].lower()))
    if not known: raise ValueError('No source FLAC tracks found')
    for f,handle in known:
        speaker=handles[handle]
        full=wav/(f.stem+'.wav')
        if not full.exists():
            temp=full.with_suffix('.tmp.wav')
            subprocess.run([FF,'-v','error','-nostdin','-y','-i',str(f),'-ac','1','-ar',str(SR),'-c:a','pcm_s16le',str(temp)],check=True)
            temp.replace(full)
        with wave.open(str(full),'rb') as fil:
            assert (fil.getnchannels(),fil.getsampwidth(),fil.getframerate())==(1,2,SR)
            data=fil.readframes(fil.getnframes())
        # Process 10-minute blocks to bound CPU memory. Timestamp boundaries remain global.
        allsp=[]
        samples=np.frombuffer(data,dtype='<i2')
        for start in range(0,len(samples),600*SR):
            a=samples[start:start+600*SR].astype(np.float32)/32768.0
            chunks=get_speech_timestamps(a,VadOptions(threshold=.38,min_speech_duration_ms=105,min_silence_duration_ms=420,speech_pad_ms=230,max_speech_duration_s=26))
            allsp.extend((start+k['start'],start+k['end']) for k in chunks)
        merged=[]
        for a,b in allsp:
            if merged and a-merged[-1][1]<=SR and b-merged[-1][0]<=28*SR: merged[-1][1]=b
            else: merged.append([a,b])
        for idx,(a,b) in enumerate(merged):
            name=f'{f.stem}-{idx:04d}.wav'
            if not (clips/name).exists(): write_wav(clips/name,data[a*2:b*2])
            rows.append(dict(id=pathlib.Path(name).stem,file=name,source_file=f.name,handle=handle,speaker=speaker,start=round(a/SR,4),end=round(b/SR,4)))
        print(f'{f.name} {speaker}: {len(merged)} speech clips, track {len(samples)/SR:.1f}s',flush=True)
    rows.sort(key=lambda r:(r['start'],r['end'],r['handle']))
    (ROOT/'clips.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    print(f'{len(rows)} shared clips; {sum(r["end"]-r["start"] for r in rows)/60:.1f} retained speech minutes across all tracks',flush=True)
def post(endpoint, data):
    req=urllib.request.Request(EE+endpoint,data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=120) as result: return json.load(result)
def granite(path):
    b64=base64.b64encode(path.read_bytes()).decode()
    reason=''
    for pass_num,(prompt,penalty) in enumerate(((GC,1.0),(GC,1.15),('transcribe the speech with proper punctuation and capitalization.',1.15))):
        try:
            r=post('chat',dict(model=MODEL,stream=False,keep_alive='3m',messages=[dict(role='user',content=prompt,images=[b64])],options=dict(temperature=0,num_predict=460,num_ctx=4096,repeat_penalty=penalty)))
            if r.get('done_reason')=='length':
                reason='output limit'; continue
            return r['message']['content'].strip(),pass_num,None
        except urllib.error.HTTPError as e:
            reason=e.read().decode(errors='replace')
            if 'health resp:' in reason or 'failed to load' in reason:
                subprocess.run(['ollama','stop',MODEL],capture_output=True,timeout=15)
                time.sleep(2)
            elif 'repeat limit' not in reason: raise RuntimeError(reason) from e
    return '',2,reason
def clock(s):
    return f'{int(s)//3600:02d}:{int(s)//60%60:02d}:{int(s)%60:02d}.{round((s-int(s))*1000):03d}'
def outputs(fn, complete):
    rows=[json.loads(x) for x in fn.read_text(encoding='utf8').splitlines()]
    folder=OUT
    for suffix in ('md','txt'):
        heading=f'# Session {SESSION} | '+'Granite Speech 5.0 2B'+' | '+('complete pass' if complete else 'sample')+'\n\nTimestamps are Craig clip boundaries, not word alignment.\n\n'
        (folder/f'merged_transcript.{suffix}').write_text(heading+'\n'.join(f'[{clock(r["start"])} - {clock(r["end"])}] {r["speaker"]}: {r["text"]}' for r in rows if r['text']),encoding='utf8')
    (folder/'merged_transcript.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
    (folder/'per_track').mkdir(exist_ok=True)
    for name in dict.fromkeys(r['handle'] for r in rows):
        (folder/'per_track'/f'{name}.json').write_text(json.dumps([r for r in rows if r['handle']==name],indent=2,ensure_ascii=False),encoding='utf8')
def run():
    manifest=ROOT/'clips.json'
    rows=json.loads(manifest.read_text(encoding='utf8'))
    checkpoint=ROOT/'transcript.jsonl'
    old=[json.loads(x) for x in checkpoint.read_text(encoding='utf8').splitlines()] if checkpoint.exists() else []
    if any(any(o.get(k)!=r[k] for k in r) for o,r in zip(old,rows)) or len(old)>len(rows):
        raise ValueError('Checkpoint does not match clip manifest; choose a new work folder')
    OUT.mkdir(parents=True,exist_ok=True)
    with checkpoint.open('a',encoding='utf8',newline='\n') as save:
        for i,r in enumerate(rows[len(old):],start=len(old)+1):
            words,retry,error=granite(ROOT/'clips'/r['file'])
            save.write(json.dumps({**r,'text':words,'retry':retry,'error':error},ensure_ascii=False)+'\n');save.flush()
            if i%50==0 or error: print(f'{i}/{len(rows)} retry={retry} error={bool(error)}',flush=True)
    outputs(checkpoint,True)
    all_rows=json.loads((OUT/'merged_transcript.json').read_text(encoding='utf8'))
    problems=[r for r in all_rows if not r['text'] or r['error']]
    (OUT/'review_flags.txt').write_text('Granite decoder gaps. Review original audio; not a hallucination or accuracy score.\n'+'\n'.join(f"{clock(r['start'])} {r['speaker']} {r['id']}: {r['error'] or 'empty text'}" for r in problems),encoding='utf8')
    print(f'Completed {len(all_rows)} clips; {len(problems)} require decoder review',flush=True)
    if problems: print('Review flagged gaps before treating the transcript as complete.',flush=True)

def main():
    global ROOT,RAW,OUT,SESSION,GC
    p=argparse.ArgumentParser(description='Local Granite Speech: preserve original Craig FLACs')
    p.add_argument('--session',required=True,type=int);p.add_argument('--work-dir',required=True,type=pathlib.Path)
    p.add_argument('--out-dir',type=pathlib.Path);p.add_argument('--keywords',required=True,help='Short session-specific glossary phrase list, comma-separated')
    a=p.parse_args(); SESSION=a.session
    session=pathlib.Path(CFG['paths']['sessions_root'])/f'Session{SESSION}'
    RAW=session/'raw'; ROOT=a.work_dir.resolve(); OUT=(a.out_dir or session/'out'/'granite').resolve()
    if not RAW.is_dir(): p.error(f'Missing source folder: {RAW}')
    if ROOT==session.resolve() or ROOT==RAW.resolve() or RAW.resolve() in ROOT.parents or OUT==RAW.resolve() or RAW.resolve() in OUT.parents: p.error('Scratch and output must not touch the source folder')
    keywords=a.keywords.strip()
    if len(keywords)>1000 or not keywords: p.error('Choose 1 to 1000 characters of glossary keywords')
    GC='transcribe the speech to text. Keywords: '+keywords
    for check in (lambda: check_ffmpeg_on_path(pathlib.Path(FF)),check_cuda):
        ok,detail=check();print(detail)
        if not ok: raise SystemExit('Preflight failed')
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(EE+'tags',timeout=10) as r: tags=json.load(r)
    if MODEL not in {m['name'] for m in tags['models']}: raise SystemExit(f'Install local Ollama model {MODEL} first')
    ROOT.mkdir(parents=True,exist_ok=True)
    identity={'session':SESSION,'keyword_prompt':GC,'model':MODEL,'source':[[f.name,f.stat().st_size,f.stat().st_mtime_ns] for f in sorted(RAW.glob('*.flac'))]}
    lock=ROOT/'source_identity.json'
    if lock.exists() and json.loads(lock.read_text(encoding='utf8'))!=identity: raise SystemExit('Source/settings changed; choose a new work directory')
    if not lock.exists() and any(ROOT.iterdir()): raise SystemExit('Use an empty work directory or resume with matching source identity')
    lock.write_text(json.dumps(identity),encoding='utf8')
    prep()
    ok,detail=check_decode(ROOT/'wav');print(detail)
    if not ok: raise SystemExit('Audio decode preflight failed')
    try: run()
    finally: post('generate',dict(model=MODEL,keep_alive=0))

if __name__=='__main__': main()
