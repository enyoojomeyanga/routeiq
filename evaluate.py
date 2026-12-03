from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report
from router import load_data, build_model

if __name__ == "__main__":
    x, y = load_data()
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    predictions = cross_val_predict(build_model(), x, y, cv=cv)
    print(classification_report(y, predictions, zero_division=0))
