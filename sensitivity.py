import json, math, numpy as np, pandas as pd
from scipy.stats import wilcoxon
C=json.load(open('candidates.json')); R=json.load(open('runs.json'))
qr={q:{int(i):v for i,v in d.items()} for q,d in json.load(open('qrels.json')).items()}
def ndcg(ranked,g,k=10):
    dcg=sum((2**g.get(i,0)-1)/math.log2(n+2) for n,i in enumerate(ranked[:k]))
    idl=sorted([(2**v-1) for v in g.values()],reverse=True)[:k]; idcg=sum(x/math.log2(n+2) for n,x in enumerate(idl))
    return dcg/idcg if idcg else np.nan
def bscore(p,bmax,bmin):
    if bmax is None and bmin is None: return 0.0
    if p is None: return 0.0
    s=1.0
    if bmax is not None and p>bmax: s=-min(1.0,(p-bmax)/bmax)
    if bmin is not None and p<bmin: s=min(s,-min(1.0,(bmin-p)/bmin))
    return s
def rank(c,wc,wb):
    sc=[(s+wc*(1.0 if c['intent_category'] and cat==c['intent_category'] else 0.0)+wb*bscore(p,c['budget_max'],c['budget_min']),i)
        for i,s,cat,p in zip(c['cands'],c['sims'],c['cat'],c['price'])]
    return [i for _,i in sorted(sc,key=lambda x:-x[0])]
# reproduce
ok=sum(rank(C[q],.3,.15)[:10]==R[q]['Full'] and rank(C[q],0,.15)[:10]==R[q]['Full−Category'] for q in C); print('reproduced',ok,len(C))
strict=[q for q in qr if any(v==2 for v in qr[q].values())]
budq=[q for q in strict if C[q]['budget_max'] is not None or C[q]['budget_min'] is not None]
WC=[0,0.02,0.05,0.1,0.15,0.2,0.3]; WB=[0,0.05,0.1,0.15,0.2,0.3,0.5]
rows=[]
for wc in WC:
  for wb in WB:
    nd=[ndcg(rank(C[q],wc,wb),qr[q]) for q in strict]
    judged=np.mean([sum(i in qr[q] for i in rank(C[q],wc,wb)[:10])/10 for q in strict])
    comp=[]
    for q in budq:
        c=C[q]; top=rank(c,wc,wb)[:10]; P=dict(zip(c['cands'],c['price']))
        pr=[P[i] for i in top if P[i] is not None]
        comp+= [ (c['budget_max'] is None or p<=c['budget_max']) and (c['budget_min'] is None or p>=c['budget_min']) for p in pr]
    rows.append(dict(w_cat=wc,w_bud=wb,ndcg10=np.mean(nd),judged10=judged,budget_compliance=np.mean(comp)*100,
                     ndcg_budgetq=np.mean([ndcg(rank(C[q],wc,wb),qr[q]) for q in budq])))
df=pd.DataFrame(rows); df.to_csv('sensitivity.csv',index=False)
print(len(strict),len(budq))
print(df.pivot(index='w_cat',columns='w_bud',values='ndcg10').round(3))
print(df.pivot(index='w_cat',columns='w_bud',values='budget_compliance').round(1))
print(df.pivot(index='w_cat',columns='w_bud',values='judged10').round(2))
print(df.pivot(index='w_cat',columns='w_bud',values='ndcg_budgetq').round(3))
# best vs dense
dense=[ndcg(R[q]['Dense'],qr[q]) for q in strict]; di=[ndcg(R[q]['Dense+Intent'],qr[q]) for q in strict]
print('dense',np.mean(dense),'d+i',np.mean(di))
for wc,wb in [(0,0.15),(0,0.3),(0.05,0.15),(0.3,0.15)]:
    x=[ndcg(rank(C[q],wc,wb),qr[q]) for q in strict]
    print(wc,wb,round(np.mean(x),3),'vs Dense p',round(wilcoxon(x,dense,zero_method='zsplit').pvalue,3),'vs D+I p',round(wilcoxon(x,di,zero_method='zsplit').pvalue,3))
