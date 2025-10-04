#!/usr/bin/env python
"""
Train and evaluate a DecisionTreeRegressor on the Boston Housing dataset.
All data ops routed through misc.py helpers.
"""
from sklearn.tree import DecisionTreeRegressor
from misc import load_data, train_test_split_xy, make_pipeline, fit_model, evaluate_model, save_model

def main():
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split_xy(df, test_size=0.2, random_state=42)
    model = DecisionTreeRegressor(random_state=42)
    # Tree doesn't need scaling
    pipe = make_pipeline(model, scale=False)
    pipe = fit_model(pipe, X_train, y_train)
    mse = evaluate_model(pipe, X_test, y_test)
    print(f"[DecisionTreeRegressor] Test MSE: {mse:.4f}")
    save_model(pipe, "artifacts/decision_tree.joblib")

if __name__ == "__main__":
    main()
