"""Generate dataset EDA figures after installing the optional plotting requirements."""
from backend.ml_pipeline import DATA, FIGURES, PROCESSED, clean_text
import pandas as pd

def main():
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        from wordcloud import WordCloud
    except ImportError:
        from backend.eda_fallback import main as svg_eda
        return svg_eda()
    FIGURES.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(DATA).dropna(subset=['company','tweet','sentiment']).drop_duplicates().copy()
    df['clean_tweet']=df.tweet.map(clean_text); sns.set_theme(style='whitegrid')
    fig,ax=plt.subplots(figsize=(7,4)); sns.countplot(data=df,x='sentiment',order=['Bearish','Bullish'],palette=['#ed6a75','#32b889'],ax=ax); ax.set_title('Tweet sentiment distribution'); fig.tight_layout(); fig.savefig(FIGURES/'class_distribution.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5)); sns.histplot(df.tweet.str.split().str.len(),bins=35,color='#4589e8',ax=ax); ax.set(title='Tweet length distribution',xlabel='Words per tweet'); fig.tight_layout(); fig.savefig(FIGURES/'tweet_length.png',dpi=160); plt.close(fig)
    top=df.company.value_counts().head(15).index
    fig,ax=plt.subplots(figsize=(11,6)); sns.countplot(data=df[df.company.isin(top)],y='company',hue='sentiment',order=top,ax=ax); ax.set_title('Company-wise sentiment (top 15 by record count)'); fig.tight_layout(); fig.savefig(FIGURES/'company_sentiment.png',dpi=160); plt.close(fig)
    for label in ['Bullish','Bearish']:
        corpus=' '.join(df.loc[df.sentiment==label,'clean_tweet'])
        WordCloud(width=1000,height=550,background_color='#0d1522',colormap='cool').generate(corpus).to_file(FIGURES/f'wordcloud_{label.lower()}.png')
    for n in (1,2):
        vec=CountVectorizer(ngram_range=(n,n),stop_words='english',max_features=20)
        matrix=vec.fit_transform(df.clean_tweet)
        counts=matrix.sum(axis=0).A1; words=vec.get_feature_names_out(); topidx=counts.argsort()[-20:]
        fig,ax=plt.subplots(figsize=(9,6)); ax.barh(words[topidx],counts[topidx],color='#4389ef'); ax.set_title(f'Most common {"unigrams" if n==1 else "bigrams"}'); fig.tight_layout(); fig.savefig(FIGURES/f'top_{n}grams.png',dpi=160); plt.close(fig)
    print(f"Saved EDA plots to {FIGURES}")

if __name__=='__main__':
    from sklearn.feature_extraction.text import CountVectorizer
    main()
