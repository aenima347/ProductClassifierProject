import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import pickle

# 1. Učitaj podatke
df = pd.read_csv("products.csv")

# 2. Čišćenje i standardizacija kolone
df.columns = df.columns.str.strip()
df = df.dropna(subset=['Product Title', 'Category Label'])
df['Category Label'] = df['Category Label'].str.strip()
df['Category Label'] = df['Category Label'].replace({
    'Mobile Phone': 'Mobile Phones',
    'CPU': 'CPUs',
    'Fridge': 'Fridge Freezers',
    'Freezer': 'Fridge Freezers'
})

# 3. Podela na trening i test skup
X = df['Product Title']
y = df['Category Label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Vektorizacija teksta
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)

# 5. Treniranje modela
model = LinearSVC()
model.fit(X_train_tfidf, y_train)

# 6. Čuvanje modela i vektorizatora
with open("final_product_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model i vektorizator su sačuvani!")