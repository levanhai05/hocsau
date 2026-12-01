import json
from models import load

m = load('byt5')
rows = [json.loads(l) for l in open('data/test.jsonl', encoding='utf8')]
rows = [r for r in rows if r['source'] != r['target'] and len(r['source']) < 90][:20]

ok = 0
for r in rows:
    p, c = m.predict(r['source'])
    ok += p == r['target']
    print('SRC :', r['source'])
    print('PRED:', p, f'({c:.2f})')
    print('GOLD:', r['target'])
    print('✅' if p == r['target'] else '❌', '\n')
print(f'Đúng hoàn toàn: {ok}/{len(rows)}')