import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Stopwords
nltk.download('stopwords')

# Lemmatizer
nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()


def preprocess_text(document):
    # Remove URLs
    document = re.sub(r'http\S+|www\S+|https\S+', '', document, flags=re.MULTILINE)

    # Remove all the special characters
    document = re.sub(r'\W', ' ', str(document))

    # Remove all single characters
    document = re.sub(r'\s+[a-zA-Z]\s+', ' ', document)

    # Remove single characters from the start
    document = re.sub(r'\^[a-zA-Z]\s+', ' ', document)

    # Substituting multiple spaces with single space
    document = re.sub(r'\s+', ' ', document, flags=re.I)

    # Removing prefixed 'b'
    document = re.sub(r'^b\s+', '', document)

    # Converting to Lowercase
    document = document.lower()

    # Lemmatization
    tokens = document.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    tokens = [word for word in tokens if word not in stopwords.words('english')]
    # tokens = [word for word in tokens if len(word) > 3]

    preprocessed_text = ' '.join(tokens)

    return preprocessed_text
