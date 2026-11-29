import re, sys, html
from datetime import datetime, timezone, timedelta
KST=timezone(timedelta(hours=9))
s=open(sys.argv[1],encoding='utf-8',errors='replace').read()
for m in re.finditer(r'<meta[^>]+(property|name)="(og:title|og:description|description)"[^>]+content="([^"]*)"',s):
    print('META',m.group(2),'=',html.unescape(m.group(3))[:300])
s=s.replace('\\"','"')
m=re.search(r'"subscriberCount":(\d+)',s); print('subscriberCount', m.group(1) if m else None)
m=re.search(r'"details":\{"backgroundImage":[^,]*,"ogThumbnail":"[^"]*","postCount":(\d+),"characterTalkWorkCount":\d+,"likeCount":(\d+),"viewCount":(\d+),"commentCount":(\d+),"role":[^,]*,"authority":[^,]*,"createdAt":(\d+)',s)
if m: print('channel postCount,likes,views,comments', m.groups()[:4], 'created', datetime.fromtimestamp(int(m.group(5)),KST).date())
for m in re.finditer(r'"membershipPlanId":(\d+),"title":"(.*?)","description":"(.*?)","status":"(\w+)","price":(\d+),"active":(\w+),"color":"[^"]*","postCount":(\d+).*?"joinedMemberCount":(\w+),"joinedMemberPercent":(\w+),"maxMembershipCount":(\w+)',s):
    print('PLAN', m.group(1), m.group(2), '| ₩'+m.group(5), m.group(4), 'posts', m.group(7), 'joined', m.group(8), 'max', m.group(10), '|', m.group(3)[:200].replace('\\n',' / '))
posts={}
for m in re.finditer(r'"postId":(\d+),"title":"(.*?)","subTitle"', s):
    pid=m.group(1); seg=s[m.end():m.end()+3000]
    def g(k, pat=r'(\d+|null|true|false)'):
        mm=re.search('"'+k+'":'+pat, seg); return mm.group(1) if mm else None
    ser=re.search(r'"series":\{"id":\d+,"seriesId":\d+,"title":"(.*?)"', seg)
    d=dict(title=m.group(2)[:75], price=g('price'), pub=g('publishedAt'), views=g('viewCount'), likes=g('likeCount'), comments=g('commentCount'), membership=g('membership'), url=g('shortUrl', r'"(.*?)"'), series=ser.group(1) if ser else None)
    if pid not in posts or (d['views'] and not posts[pid]['views']): posts[pid]=d
print('posts on page', len(posts))
for pid,p in sorted(posts.items(), key=lambda kv:int(kv[1]['pub'] or 0) if (kv[1]['pub'] or '').isdigit() else 0, reverse=True):
    dt=datetime.fromtimestamp(int(p['pub']),KST).strftime('%Y-%m-%d') if p['pub'] and p['pub'].isdigit() else '?'
    print(dt,'| ₩',p['price'],'| v',p['views'],'l',p['likes'],'c',p['comments'],'| mem',p['membership'],'|',p['series'],'|',p['title'],'|',p['url'])
