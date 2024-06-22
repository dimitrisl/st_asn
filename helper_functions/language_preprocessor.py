import re
import nltk
import html
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from collections import Counter
from nltk.tokenize import word_tokenize
import spacy


# Stopwords
nltk.download('stopwords')

# Lemmatizer
nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
nltk.download('punkt')
nlp = spacy.load('en_core_web_sm')


def unique_preprocess(text):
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


def preprocess_text(text, lemmatization=True, pos_tag=True):
    text = html.unescape(text)
    text = re.sub('quot;', "'", text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = text.replace('\\', '')
    text = text.replace('#39;s', "'")  # remove that character that seems to pop up a lot.
    text = text.lower()
    tokens = word_tokenize(text)

    if pos_tag:
        tokens = nlp(" ".join(tokens))
        tokens = [token.text + '_' + token.pos_ for token in tokens if token.text not in stop_words and len(token.text)>3]

    if lemmatization:
        lemmatizer = WordNetLemmatizer()
        if pos_tag:
            tokens = [f'{lemmatizer.lemmatize(word.split("_")[0])}_{word.split("_")[-1]}' for word in tokens]
        else:
            tokens = [lemmatizer.lemmatize(word) for word in tokens]

    tokens = [re.sub(r'[^a-zA-Z0-9]', '', word) for word in tokens]
    processed_text = ' '.join(tokens)
    return processed_text


def unique_words(document):
    unique_words = []
    for sentence in document:
        words = unique_preprocess(sentence)
        unique_words.extend(words.split(" "))
    return Counter(unique_words)
