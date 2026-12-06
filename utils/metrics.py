
from sklearn.metrics import f1_score, classification_report


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


def weighted_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="weighted")


def report(y_true, y_pred):
    print(classification_report(y_true, y_pred, digits=3))
