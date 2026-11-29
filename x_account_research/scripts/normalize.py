import json, sys, csv, re
from datetime import datetime, timezone, timedelta
KST = timezone(timedelta(hours=9))
D, h = sys.argv[1], sys.argv[2]
a = json.load(open(f'{D}/raw/{h}_timeline_all.json'))
rows = []
for x in a:
    au = (x.get('author') or {}).get('screen_name', '')
    rb = x.get('reposted_by')
    q = x.get('quote') or {}
    med = (x.get('media') or {}).get('all') or []
    kind = 'own'
    if rb and au.lower() != h.lower(): kind = 'rt_other'
    elif rb: kind = 'rt_self'
    elif x.get('replying_to'): kind = 'reply'
    if q and kind == 'own': kind = 'quote'
    text = x.get('text') or ''
    urls = [f.get('replacement') for f in (x.get('raw_text') or {}).get('facets', []) if f.get('type') == 'url']
    tags = [f.get('original') for f in (x.get('raw_text') or {}).get('facets', []) if f.get('type') == 'hashtag']
    ments = [f.get('original') for f in (x.get('raw_text') or {}).get('facets', []) if f.get('type') == 'mention']
    dt = datetime.fromtimestamp(x['created_timestamp'], KST)
    rows.append({
        'kind': kind, 'id': x['id'], 'url': x.get('url'), 'author': au,
        'author_followers': (x.get('author') or {}).get('followers'),
        'quote_author': ((q.get('author') or {}).get('screen_name') if q else ''),
        'quote_id': q.get('id', '') if q else '',
        'replying_to': x.get('replying_to') or '',
        'kst': dt.strftime('%Y-%m-%d %H:%M'), 'dow': dt.strftime('%a'), 'hour': dt.hour, 'ts': x['created_timestamp'],
        'views': x.get('views'), 'likes': x.get('likes'), 'reposts': x.get('reposts'), 'replies': x.get('replies'),
        'bookmarks': x.get('bookmarks'), 'quotes': x.get('quotes'),
        'media_types': '+'.join(m.get('type', '') for m in med), 'n_media': len(med),
        'video_sec': round(sum(m.get('duration', 0) for m in med if m.get('type') in ('video', 'gif')), 1),
        'urls': ' '.join(u for u in urls if u), 'hashtags': ' '.join(tags), 'mentions': ' '.join(m for m in ments if m),
        'sensitive': x.get('possibly_sensitive'), 'lang': x.get('lang'),
        'text': text,
    })
rows.sort(key=lambda r: -r['ts'])
json.dump(rows, open(f'{D}/{h}_posts.json', 'w'), ensure_ascii=False, indent=1)
with open(f'{D}/{h}_posts.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(h, len(rows))
