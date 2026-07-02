"""
================================================
Intelligent Multi-Class NLP Sentiment Classifier
Progree AI Internship 2026 — Task 2
Intern: Ayesha Sabir
================================================
"""

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    classification_report, f1_score,
    confusion_matrix, accuracy_score
)
from sklearn.pipeline import Pipeline

import nltk
nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)
nltk.download("omw-1.4",   quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ─── 1. Large Dataset ────────────────────────────────────────────────────────
DATA = [
    # POSITIVE (60 samples)
    ("I absolutely love this product it works perfectly",           "Positive"),
    ("Amazing experience highly recommend to everyone",             "Positive"),
    ("The customer service was outstanding and very helpful",       "Positive"),
    ("Best purchase I have ever made totally worth it",             "Positive"),
    ("Fantastic quality and delivered on time very happy",          "Positive"),
    ("This app is brilliant it makes my life so much easier",       "Positive"),
    ("Great value for money exceeded my expectations",              "Positive"),
    ("Wonderful product will definitely buy again",                 "Positive"),
    ("I am so pleased with this it works like a charm",             "Positive"),
    ("Super fast delivery and the item is exactly as described",    "Positive"),
    ("Exceptional performance I am thoroughly impressed",           "Positive"),
    ("Really happy with my purchase top quality item",              "Positive"),
    ("The team was incredibly professional and efficient",          "Positive"),
    ("Outstanding results far better than I expected",              "Positive"),
    ("Loved every bit of it will recommend to my friends",          "Positive"),
    ("Excellent service very responsive and caring team",           "Positive"),
    ("Perfect fit great material and wonderful packaging",          "Positive"),
    ("So satisfied with this experience will come back again",      "Positive"),
    ("The software is intuitive and incredibly powerful",           "Positive"),
    ("This has changed my workflow completely for the better",      "Positive"),
    ("Delightful experience from start to finish five stars",       "Positive"),
    ("Phenomenal support team solved my issue in minutes",          "Positive"),
    ("I am genuinely impressed with the overall quality",           "Positive"),
    ("Highly efficient and reliable could not ask for more",        "Positive"),
    ("The results speak for themselves absolutely brilliant",       "Positive"),
    ("This is the best thing I have bought this year",              "Positive"),
    ("Incredible value stunning design and superb performance",     "Positive"),
    ("I feel so happy using this every single day",                 "Positive"),
    ("Exceeded all expectations in every possible way",             "Positive"),
    ("Top notch quality and speedy delivery great job",             "Positive"),
    ("Really impressive product highly satisfied customer here",    "Positive"),
    ("The features are outstanding and work flawlessly",            "Positive"),
    ("Superb craftsmanship and attention to detail",                "Positive"),
    ("Very well designed intuitive and easy to use",                "Positive"),
    ("Absolutely thrilled with this purchase could not be happier", "Positive"),
    ("Brilliant product does everything advertised and more",       "Positive"),
    ("Very good experience from ordering to delivery",              "Positive"),
    ("Five stars across the board truly exceptional service",       "Positive"),
    ("The quality is amazing for the price highly recommended",     "Positive"),
    ("I was blown away by how good this product actually is",       "Positive"),
    ("Best decision I made purchasing this fantastic item",         "Positive"),
    ("This product has made my daily routine so much better",       "Positive"),
    ("Incredible build quality and performance beyond expectations", "Positive"),
    ("So glad I bought this it has exceeded all my hopes",          "Positive"),
    ("Prompt delivery great packaging and brilliant product",       "Positive"),
    ("I am beyond satisfied with this remarkable purchase",         "Positive"),
    ("The team went above and beyond to help me out",               "Positive"),
    ("Such a wonderful experience from beginning to end",           "Positive"),
    ("Stunning product that works exactly as described perfectly",  "Positive"),
    ("Could not be more impressed highly recommend this product",   "Positive"),
    ("Excellent excellent excellent so happy with everything",      "Positive"),
    ("This makes me smile every time I use it wonderful",           "Positive"),
    ("Perfect in every way I am one very happy customer",           "Positive"),
    ("I love it so much and will tell everyone about it",           "Positive"),
    ("Great product great service great experience overall",        "Positive"),
    ("Really well made durable and looks fantastic too",            "Positive"),
    ("Super impressed with the quality and finish of this product", "Positive"),
    ("Truly outstanding in every respect five stars always",        "Positive"),
    ("The best purchase I have made in a very long time",           "Positive"),
    ("Completely in love with this product it is perfect",          "Positive"),

    # NEGATIVE (60 samples)
    ("This product is terrible complete waste of money",            "Negative"),
    ("Worst experience ever I want a full refund immediately",      "Negative"),
    ("The item broke after one day very poor quality",              "Negative"),
    ("Extremely disappointed this is not what was advertised",      "Negative"),
    ("Horrible customer service they ignored all my complaints",    "Negative"),
    ("Do not buy this it stopped working within a week",            "Negative"),
    ("Absolute rubbish I regret this purchase completely",          "Negative"),
    ("Very frustrating experience nothing worked as expected",      "Negative"),
    ("The worst product I have ever used total disappointment",     "Negative"),
    ("Awful quality fell apart immediately upon opening",           "Negative"),
    ("I am extremely unhappy with this purchase",                   "Negative"),
    ("This is a scam the product looks nothing like the photos",    "Negative"),
    ("Terrible smell very poor craftsmanship and bad design",       "Negative"),
    ("Wasted my money completely do not recommend at all",          "Negative"),
    ("The support team was rude and completely unhelpful",          "Negative"),
    ("Never buying from this brand again very bad service",         "Negative"),
    ("Arrived damaged and the company refused to replace it",       "Negative"),
    ("Extremely poor performance crashes every single time",        "Negative"),
    ("Misleading description the actual product is much worse",     "Negative"),
    ("Overpriced and underperforming very bad value for money",     "Negative"),
    ("The app is buggy and keeps freezing constantly",              "Negative"),
    ("Very slow delivery and the item arrived in bad condition",    "Negative"),
    ("Completely useless product nothing as described online",      "Negative"),
    ("Regret buying this it caused more problems than it solved",   "Negative"),
    ("Shocking quality control I am appalled by this product",      "Negative"),
    ("I cannot believe how bad this product actually is",           "Negative"),
    ("Terrible terrible terrible would give zero stars if possible","Negative"),
    ("Such a disappointment I expected so much better than this",   "Negative"),
    ("The worst customer experience I have ever had in my life",    "Negative"),
    ("Do not waste your hard earned money on this rubbish",         "Negative"),
    ("Extremely poor build quality broke on first day of use",      "Negative"),
    ("I am furious with this company they are totally dishonest",   "Negative"),
    ("Complete and utter garbage would not recommend to anyone",    "Negative"),
    ("Broken on arrival and the returns process was a nightmare",   "Negative"),
    ("This company is a fraud and the product is worthless",        "Negative"),
    ("The worst investment I have made absolutely terrible",        "Negative"),
    ("Horrendous quality and even worse customer support team",     "Negative"),
    ("I am deeply unhappy and will be seeking a full refund",       "Negative"),
    ("Nothing worked from day one complete waste of time money",    "Negative"),
    ("Disgusting product that failed within hours of purchase",     "Negative"),
    ("Very very bad experience I am shocked by the poor quality",   "Negative"),
    ("This ruined my day worst product I have come across",         "Negative"),
    ("Totally unreliable product breaks down all the time",         "Negative"),
    ("I feel cheated the product is absolutely nothing as shown",   "Negative"),
    ("Beyond disappointed this is by far the worst purchase ever",  "Negative"),
    ("Useless item that does not work at all avoid at all costs",   "Negative"),
    ("Appalling service rude staff and terrible product quality",   "Negative"),
    ("I would give zero stars if I could terrible experience",      "Negative"),
    ("What a disaster from start to finish total waste of money",   "Negative"),
    ("Shocking absolutely shocking I want my money back now",       "Negative"),
    ("The product died after two uses extremely poor quality made", "Negative"),
    ("Never again this brand has lost a customer permanently",      "Negative"),
    ("Dreadful in every way possible I am utterly disappointed",    "Negative"),
    ("The item is defective and the company will not help at all",  "Negative"),
    ("Such poor quality I cannot express how disappointed I am",    "Negative"),
    ("This product is a joke and should not be sold to anyone",     "Negative"),
    ("Absolutely awful experience from ordering to delivery day",   "Negative"),
    ("Not fit for purpose poorly made and badly designed product",  "Negative"),
    ("I regret every single penny spent on this terrible product",  "Negative"),
    ("Zero stars awful product awful service awful company overall","Negative"),

    # NEUTRAL (60 samples)
    ("The package arrived on the expected delivery date",           "Neutral"),
    ("The product is okay nothing special about it",                "Neutral"),
    ("It does what it claims neither good nor bad",                 "Neutral"),
    ("Delivery was on time the item is as described",               "Neutral"),
    ("Average quality for the price paid",                          "Neutral"),
    ("The instructions were included in the box",                   "Neutral"),
    ("Works as advertised no complaints but nothing impressive",    "Neutral"),
    ("It is a standard product meets the basic requirements",       "Neutral"),
    ("The size is accurate as mentioned in the description",        "Neutral"),
    ("Received the item it is functional and does its job",         "Neutral"),
    ("The color matches what was shown in the product images",      "Neutral"),
    ("It is a decent product for everyday use",                     "Neutral"),
    ("No issues so far it is performing as expected",               "Neutral"),
    ("The packaging was simple but effective",                      "Neutral"),
    ("It is an average experience nothing to complain about",       "Neutral"),
    ("The product is fine for the price not extraordinary",         "Neutral"),
    ("Fairly standard item exactly as described online",            "Neutral"),
    ("The manual is clear and easy to follow",                      "Neutral"),
    ("Neither impressed nor disappointed with this purchase",       "Neutral"),
    ("It is a mid range product with mid range performance",        "Neutral"),
    ("The item arrived safely with adequate packaging",             "Neutral"),
    ("Acceptable quality for occasional use",                       "Neutral"),
    ("The product is usable but has room for improvement",          "Neutral"),
    ("It is what it is a basic product at a fair price",            "Neutral"),
    ("Meets expectations but does not exceed them in any way",      "Neutral"),
    ("A straightforward product that does its job adequately",      "Neutral"),
    ("Nothing outstanding but nothing terrible either just okay",   "Neutral"),
    ("The product arrived as expected in standard condition",       "Neutral"),
    ("It is a reasonable option for those on a budget",             "Neutral"),
    ("Works fine for basic tasks nothing more nothing less",        "Neutral"),
    ("I have no strong feelings either way about this product",     "Neutral"),
    ("The item is functional and serves its intended purpose",      "Neutral"),
    ("Pretty average overall but it gets the job done fine",        "Neutral"),
    ("Not the best and not the worst just an ordinary product",     "Neutral"),
    ("Delivery took the expected time and item was as described",   "Neutral"),
    ("The product is satisfactory for the price I paid",            "Neutral"),
    ("It performs adequately for what it was designed to do",       "Neutral"),
    ("A standard offering with no surprises good or bad",           "Neutral"),
    ("The quality is consistent with similar products on market",   "Neutral"),
    ("I use it regularly and it does what it is supposed to do",    "Neutral"),
    ("Nothing to write home about but it works well enough",        "Neutral"),
    ("The product is adequate for light everyday use",              "Neutral"),
    ("It came in plain packaging and works as advertised simply",   "Neutral"),
    ("An average purchase that neither delights nor disappoints",   "Neutral"),
    ("The description was accurate and delivery was on schedule",   "Neutral"),
    ("I have mixed feelings it has pros and cons equally",          "Neutral"),
    ("It is a basic product that fulfils its stated function",      "Neutral"),
    ("Standard product standard quality standard experience",       "Neutral"),
    ("The product does what it says on the packaging nothing more", "Neutral"),
    ("Works okay for the price but do not expect miracles",         "Neutral"),
    ("A reasonable purchase for someone with basic requirements",   "Neutral"),
    ("The quality is acceptable though nothing to be excited about","Neutral"),
    ("It arrived on time and is exactly what was advertised online","Neutral"),
    ("An unremarkable product that fulfils its basic purpose only", "Neutral"),
    ("Neither a great deal nor a rip off just a fair transaction",  "Neutral"),
    ("The product is fine I have no major complaints about it",     "Neutral"),
    ("It meets the minimum requirements nothing beyond that",       "Neutral"),
    ("A perfectly ordinary product with perfectly ordinary results","Neutral"),
    ("Works as intended nothing spectacular but fully functional",  "Neutral"),
    ("The item is as expected average in all respects",             "Neutral"),
]

df = pd.DataFrame(DATA, columns=["text", "sentiment"])

print("=" * 55)
print("  NLP Multi-Class Sentiment Classifier")
print("  Progree AI Internship 2026 — Ayesha Sabir")
print("=" * 55)
print(f"\n📊 Dataset Overview:")
print(f"   Total samples : {len(df)}")
print(f"   Classes       : {df['sentiment'].unique().tolist()}")
print(f"\n   Distribution:")
for label, count in df["sentiment"].value_counts().items():
    print(f"   {label:10s}: {count} samples")

# ─── 2. Text Preprocessing ───────────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def preprocess(text):
    text   = text.lower()
    text   = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

df["clean_text"] = df["text"].apply(preprocess)

print("\n✅ Text Preprocessing Done")
print("   - Lowercasing")
print("   - Punctuation removal")
print("   - Stopword removal")
print("   - Lemmatization")

# ─── 3. Train/Test Split ─────────────────────────────────────────────────────
X = df["clean_text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n📂 Train/Test Split (80/20):")
print(f"   Training samples : {len(X_train)}")
print(f"   Testing  samples : {len(X_test)}")

# ─── 4. Models ───────────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=5, random_state=42),
    "Linear SVM":          LinearSVC(max_iter=2000, C=1, random_state=42),
    "Naive Bayes":         MultinomialNB(alpha=0.3),
}

print("\n" + "=" * 55)
print("  MODEL TRAINING & EVALUATION")
print("=" * 55)

best_model      = None
best_f1         = 0
best_model_name = ""
results         = {}

for name, clf in models.items():
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=8000, sublinear_tf=True)),
        ("clf",   clf),
    ])
    pipeline.fit(X_train, y_train)
    y_pred      = pipeline.predict(X_test)
    acc         = accuracy_score(y_test, y_pred)
    f1_macro    = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    results[name] = {
        "accuracy":    round(acc * 100, 2),
        "f1_macro":    round(f1_macro * 100, 2),
        "f1_weighted": round(f1_weighted * 100, 2),
        "pipeline":    pipeline,
        "y_pred":      y_pred,
    }

    print(f"\n🤖 {name}")
    print(f"   Accuracy     : {acc*100:.2f}%")
    print(f"   F1 Macro     : {f1_macro*100:.2f}%")
    print(f"   F1 Weighted  : {f1_weighted*100:.2f}%")

    if f1_macro > best_f1:
        best_f1         = f1_macro
        best_model      = pipeline
        best_model_name = name

# ─── 5. Best Model Report ────────────────────────────────────────────────────
print("\n" + "=" * 55)
print(f"  🏆 BEST MODEL: {best_model_name}")
print("=" * 55)

y_best_pred = results[best_model_name]["y_pred"]

print("\n📋 Classification Report:")
print(classification_report(y_test, y_best_pred,
      target_names=["Negative","Neutral","Positive"]))

print("📊 Confusion Matrix:")
cm    = confusion_matrix(y_test, y_best_pred,
        labels=["Negative","Neutral","Positive"])
cm_df = pd.DataFrame(cm,
        index=["Actual Neg","Actual Neu","Actual Pos"],
        columns=["Pred Neg","Pred Neu","Pred Pos"])
print(cm_df)

# ─── 6. F1 Score Summary ─────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  F1 SCORE MATRIX — ALL MODELS")
print("=" * 55)
print(f"{'Model':<22} {'Accuracy':>10} {'F1 Macro':>10} {'F1 Weighted':>12}")
print("-" * 55)
for name, r in results.items():
    print(f"{name:<22} {r['accuracy']:>9}% {r['f1_macro']:>9}% {r['f1_weighted']:>11}%")

# ─── 7. Live Prediction Demo ─────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  🎯 LIVE PREDICTION DEMO")
print("=" * 55)

test_sentences = [
    "I love this so much it is absolutely amazing",
    "This product is completely terrible and useless",
    "The item arrived on time as expected nothing special",
    "Incredible quality best purchase I have ever made",
    "Very disappointing I want my money back immediately",
    "It is okay nothing special really just average",
    "Fantastic service highly recommended to everyone",
    "Broken on arrival very frustrating experience overall",
    "Average product does the basic job adequately",
    "Absolutely wonderful I could not be more happy",
    "Worst thing I have ever bought complete waste",
    "Delivery was standard item is as described online",
]

for sentence in test_sentences:
    clean = preprocess(sentence)
    pred  = best_model.predict([clean])[0]
    emoji = "😊" if pred=="Positive" else "😞" if pred=="Negative" else "😐"
    print(f"  {emoji} [{pred:8s}] {sentence}")

print("\n" + "=" * 55)
print("  ✅ Task 2 Complete — Progree AI Internship 2026")
print(f"  Best Model : {best_model_name}")
print(f"  Best F1    : {best_f1*100:.2f}%")
print("=" * 55)