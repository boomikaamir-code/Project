import pandas as pd
import re
import matplotlib.pyplot as plt
from textblob import TextBlob
from nltk.stem import PorterStemmer
from wordcloud import WordCloud

df = pd.read_csv("3) Sentiment dataset.csv")

df = df.dropna(subset=["Text"])

stop_words = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been",
    "to", "of", "in", "on", "at", "for", "from", "with", "and", "or",
    "but", "if", "then", "this", "that", "it", "as", "by", "about",
    "into", "after", "before", "during", "over", "under", "very",
    "i", "you", "he", "she", "we", "they", "my", "your", "our", "their"
}

stemmer = PorterStemmer()

def preprocess_text(text):
    text = text.lower()
    words = re.findall(r"[a-z]+", text)
    words = [word for word in words if word not in stop_words]
    words = [stemmer.stem(word) for word in words]
    return " ".join(words)

df["Processed_Text"] = df["Text"].apply(preprocess_text)

def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

df["Predicted_Sentiment"] = df["Text"].apply(get_sentiment)

print("Dataset Shape:")
print(df.shape)

print("\nOriginal Sentiment Distribution:")
print(df["Sentiment"].value_counts())

print("\nPredicted Sentiment Distribution:")
print(df["Predicted_Sentiment"].value_counts())

print("\nSentiment Comparison:")
print(pd.crosstab(df["Sentiment"], df["Predicted_Sentiment"]))

plt.figure(figsize=(8, 5))
df["Predicted_Sentiment"].value_counts().plot(kind="bar")
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Texts")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

text = " ".join(df["Processed_Text"])

wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate(text)

plt.figure(figsize=(12, 6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud of Sentiment Dataset")
plt.show()

df["Polarity"] = df["Text"].apply(lambda x: TextBlob(x).sentiment.polarity)

plt.figure(figsize=(8, 5))
plt.hist(df["Polarity"], bins=20)
plt.title("Sentiment Polarity Distribution")
plt.xlabel("Polarity")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

df.to_csv("sentiment_analysis_results.csv", index=False)

print("\nSentiment Analysis Completed Successfully!")
print("Results saved as sentiment_analysis_results.csv")