from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from metrics import precision, recall

# Fake data with a rare "problem" class (about 2%)
X, y = make_classification(n_samples=5000, weights=[0.98], n_features=10,
                           n_informative=4, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = [("baseline", DummyClassifier(strategy="most_frequent")),
          ("logreg", LogisticRegression(max_iter=1000))]

for name, model in models:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(name, "accuracy", round(accuracy_score(y_test, pred), 3),
          "precision", round(precision(tp, fp), 3),
          "recall", round(recall(tp, fn), 3))
