import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Initialise tools once at module level (efficient — not re-initialised per call)
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


def fix_merged_words(text: str) -> str:
    """Fix common PDF extraction errors where words are merged together."""
    # Insert space before capital letters that follow lowercase (CamelCase splitting)
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    # Fix words merged with numbers
    text = re.sub(r'([a-zA-Z])(\d)', r'\1 \2', text)
    text = re.sub(r'(\d)([a-zA-Z])', r'\1 \2', text)
    return text


def clean_text(text: str) -> str:
    """Full preprocessing pipeline: fix merged words → clean → lowercase
       → tokenise → remove stopwords → lemmatise → rejoin."""
    text = fix_merged_words(text)                    # fix garbled PDF text first
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', ' ', text)   # remove URLs
    text = re.sub(r'\S+@\S+', ' ', text)             # remove emails
    text = re.sub(r'[^a-z\s]', ' ', text)            # remove non-alpha
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return ' '.join(tokens)


def preprocess_dataframe(bf, text_column='Resume'):
    """Apply preprocessing to an entire dataframe column."""
    bf = bf.copy()
    bf['cleaned_resumes'] = bf[text_column].apply(clean_text)
    return bf