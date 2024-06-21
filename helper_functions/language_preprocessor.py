import re
import nltk
import html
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
    text = html.unescape(text)
    text = re.sub('quot;', "'", text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = text.replace('\\', '')
    text = text.replace('#39;s', "'")  # remove that character that seems to pop up a lot.
    text = text.lower()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    tokens = [re.sub(r'[^a-zA-Z0-9]', '', word) for word in tokens]
    tokens = [word for word in tokens if word if len(word) > 3]
    processed_text = ' '.join(tokens)
    return processed_text


def unique_words(document):
    unique_words = []
    for sentence in document:
        words = preprocess_text(sentence)
        unique_words.extend(words.split(" "))
    return Counter(unique_words)
