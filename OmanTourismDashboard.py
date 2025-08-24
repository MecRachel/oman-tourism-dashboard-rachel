import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from textblob import TextBlob
import plotly.express as px
import re
from nltk.corpus import stopwords
import nltk

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

st.set_page_config(page_title="Oman Tourism Insights", layout="wide")
st.title("🕌 Oman Tourism Insights Dashboard")

df = pd.read_csv("salalah_reviews.csv")
df.columns = df.columns.str.strip()
df['Full_Review'] = df['Review Title'].fillna('') + ' ' + df['Review Text'].fillna('')

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = " ".join([w for w in text.split() if w not in stop_words])
    return text

df['Cleaned_Review'] = df['Full_Review'].apply(clean_text)

def get_sentiment(text):
    polarity = TextBlob(str(text)).sentiment.polarity
    if polarity > 0.1:
        return "Positive"
    elif polarity < -0.1:
        return "Negative"
    else:
        return "Neutral"

df['Sentiment'] = df['Cleaned_Review'].apply(get_sentiment)

st.sidebar.header("Filters")
hotel_filter = st.sidebar.multiselect("Select Hotel", sorted(df['Hotel Name'].dropna().unique()))
language_filter = st.sidebar.multiselect("Select Language", sorted(df['Language'].dropna().unique()))
trip_filter = st.sidebar.multiselect("Select Trip Type", sorted(df['Trip Type'].dropna().unique()))

filtered_df = df.copy()
if hotel_filter:
    filtered_df = filtered_df[filtered_df['Hotel Name'].isin(hotel_filter)]
if language_filter:
    filtered_df = filtered_df[filtered_df['Language'].isin(language_filter)]
if trip_filter:
    filtered_df = filtered_df[filtered_df['Trip Type'].isin(trip_filter)]

st.subheader("Sentiment Distribution")
fig = px.histogram(filtered_df, x='Sentiment', color='Sentiment',
                   category_orders={'Sentiment':['Positive','Neutral','Negative']})
st.plotly_chart(fig, use_container_width=True)

st.subheader("Word Cloud of Reviews")
text = " ".join(filtered_df['Cleaned_Review'].dropna())
wc = WordCloud(width=800, height=400, background_color='white').generate(text if text else "no data")
plt.figure(figsize=(15,7))
plt.imshow(wc, interpolation='bilinear')
plt.axis('off')
st.pyplot(plt)

st.subheader("Average Ratings per Hotel")
avg_rating = filtered_df.groupby('Hotel Name', dropna=True)['Rating'].mean().sort_values(ascending=False)
st.bar_chart(avg_rating)
