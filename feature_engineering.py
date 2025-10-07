from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

from utils import CLASS_NAMES

df = pd.read_csv("Data/preprocessed.csv")
texts = df["tweet"].tolist()

tfidf = TfidfVectorizer()
tfidf.fit(texts)
tfidf_matrix = tfidf.transform(texts)
new_df = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf.get_feature_names_out())
new_df["category"] = df["category"].replace({v: i for i, v in enumerate(CLASS_NAMES)})
new_df.to_csv("Data/features.csv", index=False)
