#import  libraries

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

#import dataset

df = pd.read_csv("/content/fake_job_postings.csv", engine='python', on_bad_lines='skip')
print(df)

#combine text column

df['text'] = (
    df['title'].fillna('') + ' ' +
    df['company_profile'].fillna('') + ' ' +
    df['description'].fillna('') + ' ' +
    df['requirements'].fillna('')
)

#features and targets

X = df['text']
y = df['fraudulent']

#TF-IDF

tfidf = TfidfVectorizer(max_features=5000)
X_tfidf = tfidf.fit_transform(X)

#split data

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

#XGBoost Model

model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train, y_train)

#prediction

y_pred = model.predict(X_test)

#evaluation

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
