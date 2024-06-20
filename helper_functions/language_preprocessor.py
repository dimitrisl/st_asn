import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from collections import Counter
from nltk.tokenize import word_tokenize

# Stopwords
nltk.download('stopwords')

# Lemmatizer
nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
nltk.download('punkt')


def preprocess_text(text):
    # Remove URLs
    text = text.lower()  # Lowercasing
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)  # Remove URLs
    text = re.sub(r'<.*?>', '', text)  # Remove HTML tags
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)


def unique_words(document):
    unique_words = []
    for sentence in document:
        words = preprocess_text(sentence)
        unique_words.extend(words.split(" "))
    unique_words = Counter(unique_words)
    return unique_words
