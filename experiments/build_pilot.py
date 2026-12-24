"""Build the pilot index from profiled memes and approved random images."""
from pathlib import Path
import json,re
import numpy as np
from sklearn.cluster import KMeans

root=Path('run/pilot')
base=json.loads(Path('../personal-test-catalogue/records.json').read_text('utf8'))
h=json.loads(Path('web/ui/humor256.json').read_text('utf8'))
keys=list(h['rows'])
assert [r['id'] for r in base]==keys
# Primary topic, in the order of records.json
topics={
 's':('Учёба',r'school|study|studying|college|class|student|homework|math|university|exam|teacher|grades|professor|science|physics|history|chemistry'),
 'p':('Технологии',r'code|coding|programmer|software|computer|python|java|windows|phone|wifi|internet|google|iphone|linux|android|laptop|password|website|app|tiktok|youtube'),
 'g':('Игры',r'gaming|playstation|xbox|gamer|game|games|gta|fortnite|roblox|minecraft|nintendo|steam|pokemon|dota'),
 'r':('Отношения',r'girl|girls|boy|boys|crush|love|girlfriend|boyfriend|date|wife|husband|kiss|dating|relationship|single|valentine|married|ex'),
 'a':('Животные',r'dog|dogs|cat|cats|bird|fish|pet|puppy|kitty|chicken|animal|animals|horse|panda|monkey|frog|duck'),
 'b':('Спорт',r'sport|gym|workout|football|soccer|basketball|athlete|training|match|coach|run|running|team|player'),
 'c':('Кино и сериалы',r'movie|movies|star wars|netflix|season|episode|series|avengers|marvel|batman|anime|spongebob|disney|shrek|spiderman|film'),
 'w':('Работа и деньги',r'work|job|boss|office|money|bank|salary|cash|pay|tax|broke|rich|business|dollars|customer|interview|manager'),
 'l':('Повседневность',r'morning|sleep|life|day|house|home|mom|dad|mother|father|parents|friend|friends|weekend|family|monday|night|bed|brother|sister|people'),
 'f':('Еда',r'food|eat|eating|pizza|coffee|drink|cake|lunch|breakfast|dinner|hungry|burger|milk|bread|chocolate|cheese|restaurant'),
 'n':('События',r'news|president|government|world|russia|america|china|election|trump|war|covid|corona|christmas|halloween|year|2020|2021|2022'),
 'm':('Интернет-культура',r'meme|memes|reddit|instagram|facebook|twitter|post|comment|comments|likes|upvote|upvotes|discord|snapchat|repost|viral')
}
codes="""
ssll rmas ascl aamm mpnl spaa scmm cmma
waps lmmm slcp spbg msrl rpas lfrc mpsm
rrcr anmn cams llal rnfl spab lsnl lsfg
llrp ccla amrn ggal nsrl mlal lplm lpam
mlnw bmsp sgnp spls lsam lalm paml rrcc
mnfc rans maps flma mnra bwwc maal nagf
snmc ssrl maas nnms asrl bmfg lppp ammb
mgma nalr lsnc lclc bpml snbg sssn flfl
""".replace(' ','').replace('\n','')
assert len(codes)==256 and set(codes)<=topics.keys(),len(codes)
X=np.array(list(h['rows'].values()),float)
X=np.where(np.isnan(X),np.nanmean(X,axis=0),X)
model=KMeans(n_clusters=8,n_init=20,random_state=42).fit(X)
main=[]
for i,r in enumerate(base):
 main.append([r['id'],codes[i],int(model.labels_[i]),' '.join(filter(None,[r['ocr_raw'],r['caption']]))])
ocr={line.split('\t')[0]:line.partition('\t')[2][:400] for line in (root/'ocr.tsv').read_text('utf8').splitlines()}
rx=re.compile(r'\b(?:'+'|'.join('(?P<'+k+'>'+v[1]+')' for k,v in topics.items())+r')\b',re.I)
extra=[]
approved = {Path(row[0]).stem for row in map(json.loads,(root/'screen.jsonl').read_text().splitlines()) if row[3] and row[2]<.4}
assert len(approved)==10000 and approved<=ocr.keys()
for p in sorted((root/'images').glob('*.jpg')):
 if p.stem not in approved: continue
 text=ocr.get(p.stem,'')
 match=rx.search(text)
 extra.append(['x'+p.stem,match.lastgroup if match else '',-1,text])
assert len(extra)==10000
print(len(main),len(extra),len(ocr),sum(bool(x[1]) for x in extra),np.bincount(model.labels_))
data={'topics':{k:v[0] for k,v in topics.items()},'items':main+extra,**h}
(root/'index.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),'utf8')
