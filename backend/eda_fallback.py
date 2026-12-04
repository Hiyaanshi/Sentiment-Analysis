"""Dependency-light SVG EDA figures, used when Matplotlib/WordCloud are unavailable."""
from collections import Counter
from html import escape
import re
import pandas as pd
from backend.ml_pipeline import DATA, FIGURES, clean_text

COLORS={"Bullish":"#31b889","Bearish":"#ed6a75"}
def svg_start(w,h,title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
      '<rect width="100%" height="100%" fill="#0d1522"/>',
      f'<text x="28" y="34" fill="#e8eff9" font-family="Arial" font-size="19" font-weight="bold">{escape(title)}</text>']
def txt(x,y,s,size=12,color="#a9b8cd",attrs=""):
    return f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial" font-size="{size}" {attrs}>{escape(str(s))}</text>'
def save(name,lines):
    lines.append('</svg>'); (FIGURES/name).write_text('\n'.join(lines),encoding='utf-8')
def chart_bars(name,title,items):
    w,h=900,max(180,85+len(items)*27); a=svg_start(w,h,title); maxv=max((v for _,v,_ in items),default=1) or 1
    for i,(label,val,color) in enumerate(items):
        y=70+i*27; a.append(txt(25,y+14,label,11)); barx=270; barw=500*val/maxv
        a.append(f'<rect x="{barx}" y="{y}" width="{barw:.1f}" height="16" rx="4" fill="{color}"/>')
        shown=f'{val:.1f}%' if title.startswith('Validation Macro F1') else val
        a.append(txt(barx+barw+8,y+13,shown,10,'#d7e3f4'))
    save(name,a)
def main():
    FIGURES.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(DATA).dropna(subset=['company','tweet','sentiment']).drop_duplicates().copy()
    df['clean']=df.tweet.astype(str).map(clean_text); df['length']=df.tweet.astype(str).str.split().str.len()
    cc=df.sentiment.value_counts().to_dict(); chart_bars('class_distribution.svg','Tweet sentiment distribution',[(k,int(cc.get(k,0)),COLORS[k]) for k in ['Bullish','Bearish']])
    bins=Counter(min(int(v)//10*10,190) for v in df.length); chart_bars('tweet_length.svg','Tweet length distribution (10 word bins)',[(f'{k}–{k+9}',bins[k],'#4389ef') for k in sorted(bins)])
    company_counts=df.groupby(['company','sentiment']).size().unstack(fill_value=0); top=company_counts.sum(axis=1).nlargest(15).index
    items=[]
    for company in top:
        for label in ['Bullish','Bearish']:
            value=int(company_counts.loc[company].get(label,0)); items.append((f'{company} · {label}',value,COLORS[label]))
    chart_bars('company_sentiment.svg','Company-wise sentiment · top 15 by dataset volume',items)
    for n in [1,2]:
        counts=Counter()
        for sentence in df.clean:
            tokens=re.findall(r"[\w$%]+",sentence)
            counts.update(tuple(tokens[i:i+n]) for i in range(max(0,len(tokens)-n+1)))
        items=[(' '.join(k),v,'#4389ef') for k,v in counts.most_common(20)]
        chart_bars(f'top_{n}grams.svg',f'Most frequent {"unigrams" if n==1 else "bigrams"}',items)
    for label in ['Bullish','Bearish']:
        counts=Counter()
        for sentence in df.loc[df.sentiment==label,'clean']:
            counts.update(re.findall(r"[\w$%]+",sentence))
        words=counts.most_common(45); a=svg_start(900,570,f'{label} word cloud · common terms')
        for i,(word,count) in enumerate(words):
            x=25+(i*137)%835; y=85+(i*73)%445; size=10+int(24*count/(words[0][1] or 1)); color=COLORS[label] if i%4==0 else '#9fb6d4'
            a.append(txt(x,y,word,size,color,attrs='font-weight="600"'))
        save(f'wordcloud_{label.lower()}.svg',a)
    print(f"Saved dependency-light SVG EDA plots to {FIGURES}")

def evaluation_figures(performance):
    """Save generated validation comparison and held-out winner confusion matrix."""
    FIGURES.mkdir(parents=True,exist_ok=True)
    items=[(name,value['validation_macro_f1']*100, '#53a0ff' if name==performance['best_model'] else '#617995')
           for name,value in performance['results'].items()]
    chart_bars('model_comparison.svg','Validation Macro F1 · model selection',items)
    best=performance['results'][performance['best_model']]['confusion_matrix']
    labels=['Bearish','Bullish']; cell=105; x0=260; y0=110; a=svg_start(680,390,'Held-out test confusion matrix')
    for j,label in enumerate(labels): a.append(txt(x0+j*cell+20,y0-12,label,12,'#a9b8cd'))
    for i,label in enumerate(labels):
        a.append(txt(150,y0+i*cell+53,label,12,'#a9b8cd'))
        for j in range(2):
            val=best[i][j]; color='#194f3e' if i==j else '#49252d'
            a.append(f'<rect x="{x0+j*cell}" y="{y0+i*cell}" width="90" height="75" rx="8" fill="{color}"/>')
            a.append(txt(x0+j*cell+33,y0+i*cell+46,val,22,'#e9f2ff'))
    save('confusion_matrix.svg',a)
