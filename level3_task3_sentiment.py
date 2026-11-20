"""
Codveda Data Analytics Internship
Level 3 - Task 3: NLP Sentiment Analysis
"""

import re
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from textblob import TextBlob

from common import load_sentiment, out

sentiment_df = load_sentiment()

print("\n=== LEVEL 3, TASK 3: NLP - Sentiment Analysis ===")

STOPWORDS = set(['i','me','my','we','you','your','he','him','she','her','it','they','them',
    'this','that','these','those','am','is','are','was','were','be','been',
    'have','has','had','do','does','did','will','would','can','could',
    'a','an','the','and','but','or','as','at','by','for','with','to','from',
    'up','in','out','on','not','so','than','too','just','now','rt','via',
    'amp','im','like','get','got','its','if','of','about','after','before',
    'during','more','most','also'])

def map_sentiment(s):
    s = str(s).strip().lower()
    pos = ['positive','joy','excit','content','happy','happiness','hopeful','gratitud',
           'elation','playful','inspired','proud','compassion','serenity','enthusiasm',
           'empow','accept','determin','hope','euphoria','amus','admira','affection',
           'love','confid','satisf','zest','wonder','amazem','thrill','triumph','celebr']
    neg = ['negative','sad','hate','bad','despair','frustrat','anger','fear','sadness',
           'disgust','loneli','grief','betray','bitter','desol','heartbreak','loss',
           'resentm','helpless','jealous','devastat','envious','regret','anxiety',
           'desperat','sorrow','dark','melanch','suffer','overwhelm','isolat',
           'disappoint','embarrass','shame','intimidat','numb','bore']
    for p in pos:
        if p in s: return 'Positive'
    for n in neg:
        if n in s: return 'Negative'
    return 'Neutral'

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return ' '.join([t for t in text.split() if t not in STOPWORDS and len(t) > 2])

def get_textblob_sentiment(text):
    blob = TextBlob(str(text))
    pol = blob.sentiment.polarity
    sub = blob.sentiment.subjectivity
    if pol > 0.05: lbl = 'Positive'
    elif pol < -0.05: lbl = 'Negative'
    else: lbl = 'Neutral'
    return pol, sub, lbl

sentiment_df['Sentiment_mapped'] = sentiment_df['Sentiment'].apply(map_sentiment)
sentiment_df['clean'] = sentiment_df['Text'].apply(clean_text)
sentiment_df[['polarity','subjectivity','predicted']] = sentiment_df['Text'].apply(
    lambda x: pd.Series(get_textblob_sentiment(x)))

print(f"Sentiment distribution:\n{sentiment_df['Sentiment_mapped'].value_counts()}")
acc = (sentiment_df['predicted'] == sentiment_df['Sentiment_mapped']).mean()
print(f"TextBlob accuracy: {acc:.3f}")

colors_s = {'Positive':'#2ecc71','Negative':'#e74c3c','Neutral':'#f39c12'}
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Level 3 - Task 3: NLP Sentiment Analysis', fontsize=15, fontweight='bold')

mc = sentiment_df['Sentiment_mapped'].value_counts()
bar_cls = [colors_s.get(k,'#95a5a6') for k in mc.index]
bars = axes[0,0].bar(mc.index, mc.values, color=bar_cls, edgecolor='black', lw=0.7)
axes[0,0].set_title('Sentiment Distribution', fontweight='bold')
for b in bars: axes[0,0].text(b.get_x()+b.get_width()/2, b.get_height()+2, str(int(b.get_height())), ha='center', fontweight='bold')

for sent, color in colors_s.items():
    mask = sentiment_df['Sentiment_mapped'] == sent
    axes[0,1].hist(sentiment_df[mask]['polarity'], bins=20, alpha=0.6, label=sent, color=color, edgecolor='black', lw=0.3)
axes[0,1].axvline(0, color='black', linestyle='--', lw=1.5)
axes[0,1].set_title('Polarity by Sentiment', fontweight='bold'); axes[0,1].legend()

axes[0,2].pie(mc.values, labels=mc.index, autopct='%1.1f%%', colors=[colors_s.get(k,'#95a5a6') for k in mc.index],
              startangle=90, wedgeprops={'edgecolor':'black','linewidth':0.7})
axes[0,2].set_title('Sentiment Proportion', fontweight='bold')

if 'Platform' in sentiment_df.columns:
    ps = pd.crosstab(sentiment_df['Platform'], sentiment_df['Sentiment_mapped'])
    ps_pct = ps.div(ps.sum(axis=1),axis=0)*100
    im = axes[1,0].imshow(ps_pct.values, cmap='RdYlGn', aspect='auto', vmin=0, vmax=80)
    axes[1,0].set_xticks(range(len(ps_pct.columns))); axes[1,0].set_yticks(range(len(ps_pct.index)))
    axes[1,0].set_xticklabels(ps_pct.columns, rotation=15); axes[1,0].set_yticklabels(ps_pct.index)
    for ii in range(len(ps_pct.index)):
        for jj in range(len(ps_pct.columns)):
            axes[1,0].text(jj,ii,f'{ps_pct.iloc[ii,jj]:.0f}%',ha='center',va='center',fontsize=9,fontweight='bold')
    plt.colorbar(im, ax=axes[1,0]); axes[1,0].set_title('Sentiment % by Platform', fontweight='bold')

pos_w = Counter(' '.join(sentiment_df[sentiment_df['Sentiment_mapped']=='Positive']['clean']).split()).most_common(12)
axes[1,1].barh([w[0] for w in pos_w][::-1], [w[1] for w in pos_w][::-1], color='#2ecc71', edgecolor='black', lw=0.5)
axes[1,1].set_title('Top Words - Positive', fontweight='bold')

neg_w = Counter(' '.join(sentiment_df[sentiment_df['Sentiment_mapped']=='Negative']['clean']).split()).most_common(12)
axes[1,2].barh([w[0] for w in neg_w][::-1], [w[1] for w in neg_w][::-1], color='#e74c3c', edgecolor='black', lw=0.5)
axes[1,2].set_title('Top Words - Negative', fontweight='bold')

plt.tight_layout()
plt.savefig(out('L3_T3_Sentiment.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved L3_T3_Sentiment.png")
