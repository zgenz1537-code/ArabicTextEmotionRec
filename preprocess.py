import re
import time

import nltk
import numpy as np
import tqdm
from nltk import download
from nltk.corpus import stopwords
from nltk.stem.isri import ISRIStemmer

download("punkt")
download("punkt_tab")
download("stopwords")
download("wordnet")
download("omw-1.4")

STOPWORDS = set(stopwords.words("arabic"))
BLANK_SPACES_PATTERN = re.compile(r"\s{2,}|\t")
STEMMER = ISRIStemmer()


def remove_stopwords(text):
    new_text = [i for i in str(text).split() if i not in STOPWORDS]
    return new_text


def stemming(text):
    new_sentence = []
    for w in text:
        new_sentence.append(STEMMER.stem(w))
    return " ".join(new_sentence)


CLEANSING_TECHNIQUES = {
    "Removing Stopwords": remove_stopwords,
    "Stemming": stemming,
}


def preprocess(text):
    for technique in CLEANSING_TECHNIQUES.values():
        text = technique(text)
    return text if text else np.nan


def preprocess_df(df, text_col):
    tqdm.tqdm.pandas(desc="[INFO] PreProcessing Data")
    print("[INFO] PreProcessing Steps")
    print(
        "\n".join(
            [
                "\t [{0}] {1}".format(i + 1, tec)
                for i, tec in enumerate(CLEANSING_TECHNIQUES.keys())
            ]
        )
    )
    time.sleep(0.1)
    df[text_col] = df[text_col].progress_apply(lambda x: preprocess(x))
    return df


if __name__ == "__main__":
    import pandas as pd

    df_ = pd.read_csv("Data/final_dataset.csv")
    df_ = preprocess_df(df_, "tweet")
    df_.dropna(inplace=True)
    print("[INFO] Data Shape :: {0}".format(df_.shape))
    print("[INFO] Class Distribution")
    print(df_["category"].value_counts())
    print("[INFO] Saving PreProcessed Data")
    df_.to_csv("Data/preprocessed.csv", index=False)
