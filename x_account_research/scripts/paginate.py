import json, sys, time, subprocess, urllib.parse
D, h = sys.argv[1], sys.argv[2]
first = json.load(open(f'{D}/raw/{h}_statuses_p1.json'))
pages = [first]
seen = {r['id'] for r in first['results']}
cur = first['cursor']['bottom']
for p in range(2, 40):
    j = None
    for attempt in range(4):
        url = f'https://api.fxtwitter.com/2/profile/{h}/statuses?cursor=' + urllib.parse.quote(cur, safe='')
        r = subprocess.run(['curl', '-sS', '-m', '40', '-A', 'Mozilla/5.0', url], capture_output=True, text=True)
        try:
            j = json.loads(r.stdout)
        except Exception:
            j = {'code': -1}
        if j.get('code') == 200:
            break
        time.sleep(8 * (attempt + 1))
    if not j or j.get('code') != 200:
        print(h, 'page', p, 'failed', j.get('code') if j else None); break
    new = [x for x in j['results'] if x['id'] not in seen]
    print(h, 'page', p, 'results', len(j['results']), 'new', len(new), flush=True)
    if not new:
        break
    seen |= {x['id'] for x in new}
    pages.append(j)
    nb = (j.get('cursor') or {}).get('bottom')
    if not nb or nb == cur:
        break
    cur = nb
    time.sleep(2)
allr = []
ids = set()
for pg in pages:
    for x in pg['results']:
        if x['id'] not in ids:
            ids.add(x['id']); allr.append(x)
json.dump(allr, open(f'{D}/raw/{h}_timeline_all.json', 'w'), ensure_ascii=False)
print(h, 'TOTAL', len(allr))
