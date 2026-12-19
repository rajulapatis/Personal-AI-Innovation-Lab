import numpy as np

def evaluate_model(y_actual, y_predicted):

    TP = np.sum((y_predicted == 1) & (y_actual == 1))
    TN = np.sum((y_predicted == 0) & (y_actual == 0))
    FP = np.sum((y_predicted == 1) & (y_actual == 0))
    FN = np.sum((y_predicted == 0) & (y_actual == 1))

    accuracy = (TP + TN) / len(y_actual)

    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "TP": TP,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }