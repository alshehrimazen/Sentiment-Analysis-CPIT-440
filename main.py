# ============================================
# SENTIMENT ANALYSIS PROJECT - ULTRA FAST VERSION
# ============================================

import pandas as pd
import numpy as np
import matplotlib
# Use non-interactive backend so plt.show() doesn't block the script when
# running in a terminal or CI environment.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data (first run only). Check first to avoid blocking GUI or
# repeated downloads. Use quiet mode so downloads don't prompt.
import nltk
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# ============================================
# 1. LOAD DATASET (SMALL SAMPLE EARLY)
# ============================================

columns = ['target', 'ids', 'date', 'flag', 'user', 'text']
df_full = pd.read_csv('sentiment140.csv', encoding='latin-1', names=columns)

print("Dataset loaded successfully!")
print(f"Full dataset shape: {df_full.shape}")

# Take a SMALL random sample for everything (EDA + models)
df = df_full.sample(n=10000, random_state=42)   # 10k only – very fast

print(f"Using sample of size: {len(df)}")

print("\n===== HEAD OF DATASET (SAMPLE) =====")
print(df.head())

print("\n===== DATASET INFORMATION (SAMPLE) =====")
print(f"Number of instances (sample): {len(df)}")
print(df.dtypes)
print(df.isnull().sum())
print(df['target'].value_counts())

# ============================================
# 2. PREPROCESSING ON SAMPLE ONLY
# ============================================

df['sentiment'] = df['target'].map({0: 0, 4: 1})
df_clean = df[['text', 'sentiment']].copy()

print(f"\nRows before removing duplicates: {len(df_clean)}")
df_clean.drop_duplicates(subset=['text'], inplace=True)
print(f"Rows after removing duplicates: {len(df_clean)}")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("\nCleaning text data on sample...")
df_clean['cleaned_text'] = df_clean['text'].apply(clean_text)

stop_words = set(stopwords.words('english'))

def remove_stopwords(text):
    tokens = word_tokenize(text)
    filtered = [w for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(filtered)

df_clean['processed_text'] = df_clean['cleaned_text'].apply(remove_stopwords)
df_clean = df_clean[df_clean['processed_text'].str.len() > 0]

print(f"Final sample size after cleaning: {len(df_clean)}")

# ============================================
# 3. QUICK VISUALIZATIONS
# ============================================

plt.figure(figsize=(6, 4))
sns.countplot(data=df_clean, x='sentiment')
plt.title('Sentiment Distribution (Sample)', fontsize=13, fontweight='bold')
plt.xlabel('Sentiment (0=Neg, 1=Pos)')
plt.ylabel('Count')
plt.xticks([0, 1], ['Negative', 'Positive'])
plt.tight_layout()
plt.savefig('sentiment_distribution_fast.png', dpi=300)
plt.close()

df_clean['text_length'] = df_clean['processed_text'].apply(lambda x: len(x.split()))

plt.figure(figsize=(8, 4))
plt.hist(df_clean['text_length'], bins=30, edgecolor='black', alpha=0.7)
plt.title('Tweet Length Distribution (Sample)', fontsize=13, fontweight='bold')
plt.xlabel('Number of Words')
plt.ylabel('Frequency')
plt.xlim(0, 50)
plt.tight_layout()
plt.savefig('tweet_length_distribution_fast.png', dpi=300)
plt.close()

# Optional small word clouds (on sample, so still fast)
def generate_wordcloud(sentiment, title):
    text = ' '.join(df_clean[df_clean['sentiment'] == sentiment]['processed_text'])
    wordcloud = WordCloud(width=600, height=300, background_color='white',
                          colormap='viridis', max_words=80).generate(text)
    plt.figure(figsize=(8, 4))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'wordcloud_sample_{sentiment}.png', dpi=300)
    plt.close()

print("\nGenerating small word clouds (sample)...")
generate_wordcloud(0, 'Negative Tweets (Sample)')
generate_wordcloud(1, 'Positive Tweets (Sample)')

# ============================================
# 4. TF-IDF ON SAMPLE (VERY LIGHT)
# ============================================

X = df_clean['processed_text']
y = df_clean['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Extracting TF-IDF features (max_features=2000)...")
tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1, 1))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"Training set size: {X_train_tfidf.shape}")
print(f"Test set size: {X_test_tfidf.shape}")

# ============================================
# 5. FAST MODELS ONLY (NO SVM)
# ============================================

models = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=500, random_state=42)
}

results = {}

print("\n===== MODEL TRAINING & EVALUATION (ULTRA FAST) =====")

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    acc = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X_train_tfidf, y_train, cv=3)

    results[name] = {
        'accuracy': acc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'predictions': y_pred
    }

    print(f"{name} - Test Accuracy: {acc:.4f}")
    print(f"{name} - CV Accuracy (3-fold): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

# ============================================
# 6. SIMPLE RESULT PLOTS
# ============================================

model_names = list(results.keys())
accuracies = [results[m]['accuracy'] for m in model_names]

plt.figure(figsize=(6, 4))
bars = plt.bar(model_names, accuracies, color=['#FF6B6B', '#4ECDC4'])
plt.title('Model Accuracy Comparison (Sample)', fontsize=13, fontweight='bold')
plt.ylabel('Accuracy')
plt.ylim(0.6, 1.0)
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., h, f'{h:.3f}',
             ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.savefig('model_comparison_sample.png', dpi=300)
plt.close()

# Confusion matrices
fig, axes = plt.subplots(1, len(models), figsize=(10, 4))

for idx, (name, model) in enumerate(models.items()):
    y_pred = results[name]['predictions']
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    axes[idx].set_title(name, fontsize=11, fontweight='bold')
    axes[idx].set_ylabel('Actual')
    axes[idx].set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('confusion_matrices_sample.png', dpi=300)
plt.close()

# ============================================
# 7. SAVE SUMMARY
# ============================================

results_df = pd.DataFrame({
    'Model': model_names,
    'Test Accuracy': [results[m]['accuracy'] for m in model_names],
    'CV Mean (3-fold)': [results[m]['cv_mean'] for m in model_names],
    'CV Std (3-fold)': [results[m]['cv_std'] for m in model_names]
})
results_df.to_csv('model_results_sample.csv', index=False)

best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
print("\nBest model on sample:", best_model[0], "Accuracy:", best_model[1]['accuracy'])
print("\n✅ ULTRA FAST RUN COMPLETE")
