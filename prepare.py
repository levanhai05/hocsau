import argparse, json, random, re, unicodedata, zipfile, io
from pathlib import Path
import requests

def norm(s): return ' '.join(unicodedata.normalize('NFC',s).split())
def prepare(path=None):
    if path:
        blobs=[Path(path).read_text(encoding='utf-8-sig')]
    else:
        r=requests.get('https://github.com/VSEC2021/VSEC/archive/refs/heads/main.zip',timeout=120); r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            blobs=[z.read(n).decode('utf-8-sig') for n in z.namelist() if '/Dataset/' in n and n.lower().endswith(('.jsonl','.json','.txt'))]
    pairs=set()
    for blob in blobs:
        for line in blob.splitlines():
            try: row=json.loads(line)
            except ValueError: continue
            if not isinstance(row,dict) or not row.get('annotations'): continue
            a=sorted(row['annotations'],key=lambda x:x['id'])
            src=norm(row['text']); original=norm(' '.join(x['current_syllable'] for x in a))
            if src!=original: continue
            if any(not x['is_correct'] and not x['alternative_syllables'] for x in a): continue
            tgt=norm(' '.join(x['current_syllable'] if x['is_correct'] else x['alternative_syllables'][0] for x in a))
            if src and tgt: pairs.add((src,tgt))
    if not pairs: raise RuntimeError('Không đọc được JSONL VSEC; tải file JSONL từ kho gốc và dùng --input.')
    groups={}
    for s,t in sorted(pairs): groups.setdefault(t.casefold(),[]).append((s,t))
    keys=list(groups); random.Random(42).shuffle(keys); n=len(keys)
    if n<10: raise ValueError('Dataset quá nhỏ')
    Path('data').mkdir(exist_ok=True)
    for name,ks in [('train',keys[:int(.8*n)]),('val',keys[int(.8*n):int(.9*n)]),('test',keys[int(.9*n):])]:
        rows=[(s,t) for k in ks for s,t in groups[k]]
        # Clean controls are constructed only within each split.
        rows+= [(groups[k][0][1],groups[k][0][1]) for k in ks[::3]]
        rows=sorted(set(rows))
        with open(f'data/{name}.jsonl','w',encoding='utf8') as f:
            for s,t in rows: f.write(json.dumps({'source':s,'target':t},ensure_ascii=False)+'\n')
        print(name,len(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input');prepare(p.parse_args().input)
