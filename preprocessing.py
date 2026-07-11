import re
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


# ---------------------------------------------------
# Download required NLTK resources (only once)
# ---------------------------------------------------
@st.cache_resource
def setup_nltk():
    resources = {
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab"
    }

    for resource_path, package_name in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)

# Run setup
setup_nltk()


# ---------------------------------------------------
# Initialise preprocessing tools
# ---------------------------------------------------
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))


# ---------------------------------------------------
# Fix merged words from poorly extracted PDF text
# ---------------------------------------------------
def fix_merged_words(text: str) -> str:
    """
    Fix common PDF extraction issues where words are merged together.
    """

    # Split camelCase words
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)

    # Separate letters and numbers
    text = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", text)
    text = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", text)

    return text


# ---------------------------------------------------
# Resume preprocessing pipeline
# ---------------------------------------------------
def clean_text(text: str) -> str:
    """
    Complete preprocessing pipeline.

    Steps:
    1. Fix merged PDF words
    2. Convert to lowercase
    3. Remove URLs
    4. Remove email addresses
    5. Remove non-alphabetic characters
    6. Tokenize
    7. Remove stopwords
    8. Lemmatize
    9. Join tokens back into text
    """

    if not isinstance(text, str):
        return ""

    text = fix_merged_words(text)

    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Remove emails
    text = re.sub(r"\S+@\S+", " ", text)

    # Remove everything except letters
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords and short words
    tokens = [
        word for word in tokens
        if word not in stop_words and len(word) > 2
    ]

    # Lemmatization
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return " ".join(tokens)


# ---------------------------------------------------
# DataFrame preprocessing
# ---------------------------------------------------
def preprocess_dataframe(df, text_column="Resume"):
    """
    Apply preprocessing to an entire dataframe.
    """

    df = df.copy()

    df["cleaned_resumes"] = df[text_column].apply(clean_text)

    return df
