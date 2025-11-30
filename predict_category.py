# predict_category.py
import pickle

# 1️⃣ Učitaj sačuvani model i TF-IDF vektorizator
with open("final_product_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# 2️⃣ Funkcija za predikciju kategorije
def predict_category(product_title):
    product_vector = vectorizer.transform([product_title])
    category = model.predict(product_vector)[0]
    return category

# 3️⃣ Interaktivno testiranje
print("Unesi naziv proizvoda (ili 'exit' za izlazak):")
while True:
    user_input = input("> ")
    if user_input.lower() == "exit":
        print("Završeno.")
        break
    category = predict_category(user_input)
    print(f"Kategorija: {category}\n")