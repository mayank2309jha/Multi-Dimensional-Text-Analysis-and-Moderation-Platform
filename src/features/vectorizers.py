from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer

from configs import config


def build_tfidf(train_texts, test_texts, max_features: int = config.TFIDF_MAX_FEATURES):
    # Fit on train only. The original notebooks fit TfidfVectorizer on the full
    # dataset before splitting into train/test, which leaks test-set vocabulary
    # statistics (IDF weights) into training.
    vectorizer = TfidfVectorizer(max_features=max_features)
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return vectorizer, X_train, X_test


def build_count(train_texts, test_texts, max_features: int = 1000):
    vectorizer = CountVectorizer(max_features=max_features)
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return vectorizer, X_train, X_test


def build_hashing(train_texts, test_texts, n_features: int = 1000):
    vectorizer = HashingVectorizer(n_features=n_features)
    X_train = vectorizer.transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return vectorizer, X_train, X_test
