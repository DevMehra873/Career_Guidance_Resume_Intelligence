import re
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer


# Create a tokenizer that preserves technical terms
tokenizer = RegexpTokenizer(
    r"(?<!\w)\.?[a-zA-Z0-9]+(?:[.+#][a-zA-Z0-9]+|[+#])*"
)

# Load English stopwords
STOPWORDS = set(stopwords.words("english"))


def clean_text(text):
    """Clean and normalize text."""

    text = text.lower()

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove unwanted characters but preserve technical symbols
    text = re.sub(
        r"[^a-z0-9\s+#.]", " ", text
    )

    # Normalize whitespace again
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize_text(text):
    """Tokenize text and remove stopwords."""

    tokens = tokenizer.tokenize(text.lower())

    # Remove stopwords, but preserve technical terms
    filtered_tokens = [
        token for token in tokens
        if token not in STOPWORDS
    ]

    return filtered_tokens


def preprocess_text(text):
    """Return cleaned text and filtered tokens."""

    cleaned_text = clean_text(text)
    tokens = tokenize_text(cleaned_text)

    # Reconstruct clean text from filtered tokens
    filtered_text = " ".join(tokens)

    return {
        "cleaned_text": filtered_text,
        "tokens": tokens
    }