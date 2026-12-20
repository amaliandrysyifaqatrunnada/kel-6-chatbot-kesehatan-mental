import csv,collections,json,statistics
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import preprocess as P
rows=list(csv.DictReader(open('data/dataset_siap.csv',encoding='utf-8')))
print(len(rows))
for t in ["I can't sleep.","I don't want to talk about it.","Nothing makes sense anymore","I want to kill myself","Is anyone there?","No i don't want to feel this way"]:
    print(repr(t),'->',P.prapemrosesan(t))
tok=[r['pola_bersih'].split() for r in rows]
print("kosong setelah prapemrosesan:",[r['pola'] for r in rows if not r['pola_bersih'].strip()])
L=[len(t) for t in tok]; print("token/pola min,median,max,mean",min(L),statistics.median(L),max(L),round(statistics.mean(L),2))
docs=[r['pola_bersih'] for r in rows if r['pola_bersih'].strip()]
print("TF-IDF unigram",TfidfVectorizer(token_pattern=r"\S+").fit_transform(docs).shape)
print("TF-IDF uni+bigram",TfidfVectorizer(token_pattern=r"\S+",ngram_range=(1,2)).fit_transform(docs).shape)
neg=[r for r in rows if any(w in P.NEGASI for w in P.tokenisasi(P.bersih(P.case_folding(r['pola']))))]
print("pola dengan negasi",len(neg),"tetap ada:",all(any(w in P.NEGASI for w in r['pola_bersih'].split()) for r in neg))
kat=collections.Counter(r['kategori'] for r in rows); print(kat)
tag=collections.Counter(r['tag'] for r in rows); print("tag",len(tag),"1 pola",sum(1 for v in tag.values() if v==1),">=2",sum(1 for v in tag.values() if v>=2),"pola pada tag>=2",sum(v for v in tag.values() if v>=2))
y=[r['kategori'] for r in rows]; X_=[r['pola_bersih'] for r in rows]
a,b,ya,yb=train_test_split(X_,y,test_size=0.2,random_state=42,stratify=y)
print("kategori split",len(a),len(b),dict(collections.Counter(yb)))
sub=[r for r in rows if tag[r['tag']]>=2]; ys=[r['tag'] for r in sub]
try:
    a,b,ya,yb=train_test_split([r['pola_bersih'] for r in sub],ys,test_size=0.2,random_state=42,stratify=ys); print('tag split',len(a),len(b))
except ValueError as e:
    print('Split stratified tingkat tag tidak mungkin:',e)
print(sorted(collections.Counter(tag.values()).items()))
