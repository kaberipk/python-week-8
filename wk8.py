import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from datetime import datetime
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="CORD-19 Data Explorer",
    page_icon="📊",
    layout="wide"
)

# App title
st.title("CORD-19 Research Dataset Analysis")
st.write("Explore COVID-19 research papers metadata")

# Load data
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/metadata.csv', low_memory=False)
        return df
    except FileNotFoundError:
        st.error("Data file not found. Please make sure 'data/metadata.csv' exists.")
        return pd.DataFrame()

df = load_data()

if df.empty:
    st.stop()

# Sidebar for filters
st.sidebar.header("Filters")

# Show basic info
if st.sidebar.checkbox("Show dataset info"):
    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Papers", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())
    
    st.write("**First few rows:**")
    st.dataframe(df.head())

# Data cleaning
st.sidebar.subheader("Data Cleaning")

# Handle missing values
if st.sidebar.checkbox("Handle missing values"):
    # Extract year from publish_time
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df['year'] = df['publish_time'].dt.year
    
    # Fill missing years with mode
    mode_year = df['year'].mode()[0]
    df['year'] = df['year'].fillna(mode_year)
    
    # Fill other missing values
    df['journal'] = df['journal'].fillna('Unknown')
    df['abstract'] = df['abstract'].fillna('No abstract available')

# Analysis section
st.header("Data Analysis")

# 1. Publications over time
st.subheader("Publications Over Time")
year_counts = df['year'].value_counts().sort_index()

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(year_counts.index.astype(str), year_counts.values)
ax.set_xlabel('Year')
ax.set_ylabel('Number of Publications')
ax.set_title('COVID-19 Publications by Year')
plt.xticks(rotation=45)
st.pyplot(fig)

# 2. Top journals
st.subheader("Top Journals")
top_journals = df['journal'].value_counts().head(10)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top_journals.index, top_journals.values)
ax.set_xlabel('Number of Publications')
ax.set_title('Top 10 Journals by Publication Count')
st.pyplot(fig)

# 3. Word cloud of titles
st.subheader("Word Cloud of Paper Titles")
# Combine all titles
all_titles = ' '.join(title for title in df['title'].dropna())

# Generate word cloud
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_titles)

fig, ax = plt.subplots(figsize=(10, 5))
ax.imshow(wordcloud, interpolation='bilinear')
ax.axis('off')
ax.set_title('Most Frequent Words in Paper Titles')
st.pyplot(fig)

# 4. Sources of publications
st.subheader("Publications by Source")
source_counts = df['source_x'].value_counts().head(10)

fig, ax = plt.subplots(figsize=(10, 6))
ax.pie(source_counts.values, labels=source_counts.index, autopct='%1.1f%%')
ax.set_title('Top 10 Sources of Publications')
st.pyplot(fig)

# Interactive exploration
st.header("Interactive Exploration")

# Year range selector
min_year = int(df['year'].min())
max_year = int(df['year'].max())
year_range = st.slider(
    "Select year range:",
    min_value=min_year,
    max_value=max_year,
    value=(min_year, max_year)
)

# Filter data based on selection
filtered_df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

# Show filtered results
st.write(f"**Papers published between {year_range[0]} and {year_range[1]}:** {len(filtered_df)}")

# Show sample of filtered data
if st.checkbox("Show sample of filtered data"):
    st.dataframe(filtered_df[['title', 'journal', 'year']].head(10))

# Footer
st.markdown("---")
st.markdown("### About")
st.markdown("""
This app analyzes the CORD-19 dataset containing metadata about COVID-19 research papers.
The dataset is available on [Kaggle](https://www.kaggle.com/allen-institute-for-ai/CORD-19-research-challenge).
""")