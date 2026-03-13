# 🍚 Jollof Rice Conflict Predictor

> A  Machine Learning project that predicts the sentiment of tweets about the Ghana vs Nigeria Jollof Rice debate — one of West Africa's greatest ongoing rivalries.

---

## 🤔 What Is This Project?

If you have ever been on Twitter/X during a West African gathering online, you already know — the Ghana vs Nigeria Jollof Rice debate never ends. People are passionate, opinionated, and sometimes downright aggressive about their rice.

This project uses **Machine Learning** to read a tweet about Jollof Rice and automatically predict whether the tweet is:

- 😄 **Positive** — celebrating, praising, expressing love for a side
- 😤 **Negative** — arguing, insulting, dismissing the other side
- 😐 **Neutral** — observing, comparing, staying out of it

It is a fun and lighthearted project built to teach the fundamentals of Natural Language Processing (NLP) and Machine Learning in a way that is culturally relevant and genuinely entertaining.

---

## 🎯 What You Will Learn

By going through this project you will understand:

- How to load and explore a real dataset using **pandas**
- How to **clean text data** (remove links, symbols, noise)
- What **TF-IDF** is and how it converts words into numbers a model can understand
- How to **train two ML models** and compare their performance
- How to **evaluate** a model using precision, recall, and F1 score
- How to use a trained model to **predict on brand new data**

---

## 📁 Project Structure

```
jollof-rice-predictor/
│
├── jollof_tweets.csv          # Dataset — 900 labeled tweets
├── jollof_ml_project.py       # Main ML project (run this)
└── README.md                  # You are reading this
```

---

## 📊 The Dataset

The dataset contains **900 tweets** about the Jollof Rice debate, perfectly balanced across three sentiment classes:

| Sentiment | Count | Description |
|-----------|-------|-------------|
| 😄 Positive | 300 | Tweets praising a side or celebrating Jollof |
| 😤 Negative | 300 | Tweets arguing, dismissing, or insulting |
| 😐 Neutral | 300 | Tweets observing or staying neutral |

Each row in the CSV contains:

| Column | Description |
|--------|-------------|
| `tweet_id` | Unique ID for the tweet |
| `text` | The actual tweet content |
| `created_at` | When the tweet was posted |
| `likes` | Number of likes |
| `retweets` | Number of retweets |
| `replies` | Number of replies |
| `collected_at` | When we collected the data |
| `sentiment` | The label — positive, negative, or neutral |

---

## 🛠️ How to Set It Up

### Step 1 — Make Sure Python Is Installed

Check by running this in your terminal:

```bash
python --version
```

You need Python 3.7 or higher. Download it at [python.org](https://python.org) if needed.

### Step 2 — Install the Required Libraries

```bash
pip install pandas scikit-learn
```

That is all you need. Two libraries.

### Step 3 — Download the Project Files

Download or clone this repository and make sure both files are in the same folder:

```
jollof_tweets.csv
jollof_ml_project.py
```

### Step 4 — Run the Project

```bash
python jollof_ml_project.py
```

That is it. The full ML pipeline runs from start to finish.

---

## 🔍 How the Code Works — Step by Step

Here is exactly what happens when you run the project:

### Step 1 — Import Tools
```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
```
Think of this like opening your toolbox before starting work.

---

### Step 2 — Load the Data
```python
df = pd.read_csv("jollof_tweets.csv")
```
Reads all 900 tweets from the CSV file into Python as a table you can work with.

---

### Step 3 — Clean the Text

Raw tweets are messy. They contain links, @mentions, hashtag symbols, punctuation, and random capitalization. The model does not need any of that — it only needs the meaningful words.

```python
def clean_tweet(text):
    text = text.lower()                        # make everything lowercase
    text = re.sub(r"http\S+", "", text)        # remove links
    text = re.sub(r"@\w+", "", text)           # remove @mentions
    text = re.sub(r"#(\w+)", r"\1", text)      # remove # but keep the word
    text = re.sub(r"[^\w\s]", "", text)        # remove punctuation
    return text
```

Before: `"Ghana jollof is FIRE 🔥 https://t.co/abc @foodlover #GhanaJollof"`

After: `"ghana jollof is fire ghanajollof"`

---

### Step 4 — Define Input and Output

```python
X = df["clean_text"]   # Input: what we feed the model
y = df["sentiment"]    # Output: what we want it to predict
```

In machine learning, `X` is always the input and `y` is always the target you are trying to predict.

---

### Step 5 — Split Into Train and Test

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
```

We split the data into two parts:
- **Training set (80%)** — 720 tweets the model learns from
- **Test set (20%)** — 180 tweets the model has never seen, used to check if it really learned

> ⚠️ You must never test a model on the same data it trained on. That would be like giving a student the exam answers before the exam. The results would look perfect but mean nothing.

---

### Step 6 — Convert Words to Numbers

Machine learning models cannot read text. They only understand numbers. **TF-IDF** (Term Frequency-Inverse Document Frequency) solves this by converting each tweet into a row of numbers.

```python
vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
```

**What TF-IDF does in plain English:**
- It builds a vocabulary of the most important words across all tweets
- Words that appear a lot in one tweet but rarely in others get higher scores
- Common words like "the", "is", "and" are ignored automatically
- Each tweet becomes a row of numbers representing word importance scores

---

### Step 7 — Train Two Models

```python
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_tfidf, y_train)
```

**Model 1: Naive Bayes**
A simple and fast model that works surprisingly well with text. It calculates the probability of a tweet belonging to each class and picks the highest one.

**Model 2: Logistic Regression**
A more powerful model that finds patterns and boundaries between classes. Usually more accurate for sentiment analysis.

---

### Step 8 — Evaluate the Models

```python
print(classification_report(y_test, predictions))
```

This shows you three important numbers for each class:

| Metric | What It Means |
|--------|---------------|
| **Precision** | When the model predicted "positive", how often was it actually positive? |
| **Recall** | Of all the actual positive tweets, how many did the model correctly find? |
| **F1 Score** | The balance between precision and recall. Closer to 1.0 is better. |

---

### Step 9 — Predict on New Tweets

```python
predict_sentiment("Ghana jollof is the greatest food ever created!")
# Output: 😄 POSITIVE — Confidence: 81.9%

predict_sentiment("Nigeria jollof is just burnt tomato and rice")
# Output: 😤 NEGATIVE — Confidence: 58.9%
```

Once trained, the model can predict the sentiment of any tweet you give it.

---

## 📈 Results

Both models perform very well on this dataset:

| Model | Accuracy |
|-------|----------|
| Naive Bayes | ~100% |
| Logistic Regression | ~100% |

> **Note:** The high accuracy is because this is a clean, structured sample dataset. When you replace it with real tweets collected from Twitter/X, accuracy will drop — usually to around 70-85%. That is completely normal and expected. Real-world data is messy and that is where the real learning happens.

---

## 🚀 What to Try Next

Once you are comfortable with this project, here are some ways to take it further:

1. **Collect real tweets** using the Twitter/X API and replace the sample dataset
2. **Add more features** — use likes and retweet counts alongside text for predictions
3. **Try new models** — experiment with Support Vector Machines (SVM) or Random Forest
4. **Build a web app** — wrap the model in a simple Streamlit app so anyone can type a tweet and get a prediction
5. **Track sentiment over time** — does the debate heat up on weekends? After big events?

---

## 🧠 Key Concepts Glossary

| Term | Plain English Explanation |
|------|--------------------------|
| **Machine Learning** | Teaching a computer to make decisions by showing it examples |
| **Sentiment Analysis** | Figuring out whether a piece of text is positive, negative, or neutral |
| **NLP (Natural Language Processing)** | Getting computers to understand and work with human language |
| **TF-IDF** | A method for converting words into numbers based on how important they are |
| **Training Data** | The examples the model learns from |
| **Test Data** | New examples the model has never seen, used to check if it really learned |
| **Precision** | When the model makes a prediction, how often is it right? |
| **Recall** | Of all the correct answers, how many did the model find? |
| **F1 Score** | A single number that balances precision and recall |
| **Naive Bayes** | A fast, probability-based model that works well for text |
| **Logistic Regression** | A classification model that finds decision boundaries between classes |

---

## 📦 Requirements

```
python >= 3.7
pandas
scikit-learn
```

Install with:
```bash
pip install pandas scikit-learn
```

---

## 👤 Author

Built by **Abdul** as a beginner ML project exploring sentiment analysis through the lens of West African food culture and the greatest culinary debate of our time.

---

## 📄 License

This project is open source and free to use for learning purposes.

---

> *"What you feed the model is what it will return. Garbage in, garbage out."*
> — A fundamental truth in Machine Learning
