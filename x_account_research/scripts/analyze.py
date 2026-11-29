import json, sys, statistics as st, collections
D = sys.argv[1]
def med(v): v=[x for x in v if x is not None]; return round(st.median(v)) if v else None
for h, since in [('ssshs0321', '2000'), ('mintchocochoco8', '2025-10-01')]:
    r = json.load(open(f'{D}/{h}_posts.json'))
    own = [x for x in r if x['kind'] in ('own', 'quote', 'rt_self') and x['author'].lower() == h.lower() and x['kst'] >= since]
    print('=' * 20, h, 'own posts', len(own), own[-1]['kst'], '->', own[0]['kst'])
    print('kinds', collections.Counter(x['kind'] for x in own))
    # monthly
    mon = collections.defaultdict(list)
    for x in own: mon[x['kst'][:7]].append(x)
    print('month | n | med views | med likes | med bm | max views')
    for m in sorted(mon):
        v = mon[m]; print(m, len(v), med([x['views'] for x in v]), med([x['likes'] for x in v]), med([x['bookmarks'] for x in v]), max(x['views'] or 0 for x in v))
    print('overall med views', med([x['views'] for x in own]), 'likes', med([x['likes'] for x in own]), 'rt', med([x['reposts'] for x in own]), 'replies', med([x['replies'] for x in own]), 'bm', med([x['bookmarks'] for x in own]))
    tv = sum(x['views'] or 0 for x in own); tl = sum(x['likes'] or 0 for x in own); tb = sum(x['bookmarks'] or 0 for x in own); trt = sum(x['reposts'] or 0 for x in own); trp = sum(x['replies'] or 0 for x in own)
    print('totals views', tv, 'likes', tl, 'bm', tb, 'rt', trt, 'replies', trp, '| like/view %.2f%% bm/view %.2f%% rt/view %.3f%%' % (100*tl/tv, 100*tb/tv, 100*trt/tv))
    # hour / dow
    hr = collections.Counter(x['hour'] for x in own); dw = collections.Counter(x['dow'] for x in own)
    print('hours', sorted(hr.items())); print('dow', dw.most_common())
    # hour bucket median views
    bk = collections.defaultdict(list)
    for x in own:
        b = '00-05' if x['hour'] < 6 else '06-11' if x['hour'] < 12 else '12-17' if x['hour'] < 18 else '18-23'
        bk[b].append(x['views'])
    print('hour bucket med views', {k: (len(v), med(v)) for k, v in sorted(bk.items())})
    # media
    def mt(x):
        t = x['media_types']
        if 'video' in t and 'photo' in t: return 'video+photo'
        if 'video' in t: return 'video'
        if 'photo' in t: return 'photo'
        return 'text'
    mg = collections.defaultdict(list)
    for x in own: mg[mt(x)].append(x)
    print('media', {k: (len(v), 'medV', med([y['views'] for y in v]), 'medL', med([y['likes'] for y in v]), 'medB', med([y['bookmarks'] for y in v])) for k, v in mg.items()})
    # link vs no link
    lk = collections.defaultdict(list)
    for x in own:
        dom = 'none'
        u = x['urls']
        if 'pd-ing' in u: dom = 'pd-ing'
        elif 'posty' in u: dom = 'postype'
        elif 'ctee' in u: dom = 'ctee'
        elif u: dom = 'other'
        lk[dom].append(x)
    print('link', {k: (len(v), 'medV', med([y['views'] for y in v]), 'medL', med([y['likes'] for y in v])) for k, v in lk.items()})
    # hashtags
    tg = collections.Counter(t for x in own for t in x['hashtags'].split())
    print('hashtags', tg.most_common(15))
    # durations
    vd = collections.Counter(x['video_sec'] for x in own if 'video' in x['media_types'])
    print('video_sec', vd.most_common(10))
    # top 7
    print('TOP views')
    for x in sorted(own, key=lambda x: -(x['views'] or 0))[:7]:
        print(' ', x['kst'], x['views'], x['likes'], x['reposts'], x['bookmarks'], x['url'], '|', x['text'].replace('\n', ' / ')[:60])
    print('TOP like/view (views>=10000)')
    for x in sorted([y for y in own if (y['views'] or 0) >= 10000], key=lambda x: -(x['likes'] / x['views']))[:5]:
        print(' ', x['kst'], x['views'], x['likes'], '%.2f%%' % (100 * x['likes'] / x['views']), x['url'], '|', x['text'].replace('\n', ' / ')[:60])
    # gaps
    ts = sorted(x['ts'] for x in own)
    gaps = sorted(((b - a) / 86400, a, b) for a, b in zip(ts, ts[1:]))[-4:]
    import datetime as dt
    print('longest gaps (days)', [(round(g, 1), dt.datetime.fromtimestamp(a).date().isoformat(), dt.datetime.fromtimestamp(b).date().isoformat()) for g, a, b in gaps])
    # first-line style
    print('avg text len', round(st.mean(len(x['text']) for x in own)), 'has quote-dialogue', sum(1 for x in own if '"' in x['text'] or '“' in x['text']), 'has 🔞', sum(1 for x in own if '🔞' in x['text']), 'mentions AI', sum(1 for x in own if 'ai' in x['text'].lower()))
    print('follower count observed', own[0]['author_followers'])
