import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import numpy as np
from datetime import datetime

try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

# Sample social media data 
tweets = [
    "Love this new iPhone! Best upgrade ever. #Apple",
    "Terrible customer service from airline. Never again!",
    "Neutral take: the movie was okay, nothing special.",
    "Can't wait for the concert! #Excited #Music",
    "Disappointed with delayed shipment from Amazon.",
    "Great product, fast delivery. Highly recommend!",
    "Bugs everywhere in app update. Fix it please!",
    "Meh, nothing special about this brand. Average.",
    "Absolutely love the new Tesla features!",
    "Worst experience ever with bank customer service."
]

print("Analyzing", len(tweets), "social media posts...\n")

# Initialization
sid = SentimentIntensityAnalyzer()

# Preprocess function
def preprocess(text):
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)  # Remove URLs
    text = re.sub(r'@\w+|\#', '', text)  # Remove mentions/hashtags
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    return text.lower().strip()

# Analyzing sentiment for all tweets
data = []
for i, tweet in enumerate(tweets):
    processed = preprocess(tweet)
    scores = sid.polarity_scores(tweet)
    compound = scores['compound']
    sentiment = 'positive' if compound >= 0.05 else 'negative' if compound <= -0.05 else 'neutral'
    
    data.append({
        'id': i+1,
        'original': tweet,
        'processed': processed,
        'compound': round(compound, 3),
        'positive': round(scores['pos'], 3),
        'negative': round(scores['neg'], 3),
        'neutral': round(scores['neu'], 3),
        'sentiment': sentiment
    })

# Creating DataFrame
df = pd.DataFrame(data)
print("Sentiment Analysis Results:")
print(df[['id', 'original', 'compound', 'sentiment']])
print("\n" + "="*80 + "\n")

# VISUALIZATION 
# Sentiment Distribution Pie Chart
plt.figure(figsize=(10, 8))
sentiment_counts = df['sentiment'].value_counts()
plt.subplot(2, 2, 1)
plt.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%', startangle=90)
plt.title('Sentiment Distribution')

# Compound Scores Bar Plot
plt.subplot(2, 2, 2)
sns.barplot(data=df, x='sentiment', y='compound')
plt.title('Average Compound Scores by Sentiment')
plt.ylim(-1, 1)

# Positive vs Negative Scores
plt.subplot(2, 2, 3)
score_means = df[['positive', 'negative', 'neutral']].mean()
score_means.plot(kind='bar', color=['green', 'red', 'gray'])
plt.title('Average Sentiment Component Scores')
plt.ylabel('Score')
plt.xticks(rotation=0)

# Individual Tweet Scores
plt.subplot(2, 2, 4)
plt.scatter(range(len(df)), df['compound'], c=df['sentiment'].map({'positive':'green', 'negative':'red', 'neutral':'gray'}), s=100)
plt.axhline(y=0.05, color='g', linestyle='--', alpha=0.5, label='Positive Threshold')
plt.axhline(y=-0.05, color='r', linestyle='--', alpha=0.5, label='Negative Threshold')
plt.xlabel('Tweet ID')
plt.ylabel('Compound Score')
plt.title('Individual Tweet Sentiment Scores')
plt.legend()

plt.tight_layout()
plt.show()

# Summary Statistics
print("\nSUMMARY STATISTICS:")
print(f"Total Posts: {len(df)}")
print(f"Positive: {len(df[df['sentiment']=='positive'])} ({len(df[df['sentiment']=='positive'])/len(df)*100:.1f}%)")
print(f"Negative: {len(df[df['sentiment']=='negative'])} ({len(df[df['sentiment']=='negative'])/len(df)*100:.1f}%)")
print(f"Neutral: {len(df[df['sentiment']=='neutral'])} ({len(df[df['sentiment']=='neutral'])/len(df)*100:.1f}%)")
print(f"Average Compound Score: {df['compound'].mean():.3f}")

# Show top positive and negative tweets
print("\nTOP 3 POSITIVE TWEETS:")
print(df[df['sentiment']=='positive'][['original', 'compound']].head(3).to_string(index=False))
print("\nTOP 3 NEGATIVE TWEETS:")
print(df[df['sentiment']=='negative'][['original', 'compound']].head(3).to_string(index=False))

print("\nAnalysis Complete! ")
