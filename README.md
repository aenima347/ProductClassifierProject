# Product Classifier Project

## Opis projekta
Ovaj projekat automatski klasifikuje proizvode u kategorije na osnovu naziva proizvoda.  
Cilj je da proces unosa proizvoda na online platformi bude brži, jednostavniji i precizniji, bez potrebe za ručnom klasifikacijom.

## Struktura projekta
- `products.csv` – dataset sa više od 30.000 proizvoda
- `Product_Classifier_Analysis.ipynb` – Jupyter sveska sa kompletnom analizom, inženjeringom karakteristika i treniranjem modela
- `train_model.py` – skripta za treniranje i čuvanje modela
- `predict_category.py` – skripta za interaktivno testiranje modela (unos naslova proizvoda → dobijanje kategorije)
- `final_product_model.pkl` – sačuvani Linear SVC model
- `tfidf_vectorizer.pkl` – sačuvani vektorizator za obradu teksta