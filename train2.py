#!/usr/bin/env python
"""
Train and evaluate a KernelRidge regressor on the Boston Housing dataset.
All data ops routed through misc.py helpers.
"""
from sklearn.kernel_ridge import KernelRidge
from misc import load_data, train_test_split_xy, make_pipeline, fit_model, evaluate_model, save_model

def main():
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split_xy(df, test_size=0.2, random_state=42)
    # RBF kernel is common; scaling helps kernel methods
    model = KernelRidge(alpha=1.0, kernel="rbf")
    pipe = make_pipeline(model, scale=True)
    pipe = fit_model(pipe, X_train, y_train)
    mse = evaluate_model(pipe, X_test, y_test)
    print(f"[KernelRidge] Test MSE: {mse:.4f}")
    save_model(pipe, "artifacts/kernel_ridge.joblib")

if __name__ == "__main__":
    main()
