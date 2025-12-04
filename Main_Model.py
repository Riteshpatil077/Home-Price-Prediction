import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import pickle

def main():
    # 1. Load Data
    print("Loading data...")
    try:
        df = pd.read_csv('dataset.csv')
    except FileNotFoundError:
        print("Error: dataset.csv not found.")
        return

    print("Dataset loaded successfully:")
    print(df.head())

    # 2. Feature Engineering & Selection
    X = df[['Location', 'Area', 'NumberOfRooms']]
    y = df['Price']

    categorical_features = ['Location']
    numeric_features = ['Area', 'NumberOfRooms']

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
            ('num', 'passthrough', numeric_features)
        ])

    # Model Pipeline
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])

    # Train-Test Split
    print("\nSplitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train
    print("Training model...")
    model.fit(X_train, y_train)

    # Predict
    print("Evaluating model...")
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Mean Squared Error: {mse:,.2f}")
    print(f"R^2 Score: {r2:.4f}")


    # This Save Actual vs Predicted in results
    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    })
    results.to_csv("results.csv", index=False)

    #Save Model Metrics
    metrics = pd.DataFrame([{
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2
    }])
    metrics.to_csv("metrics.csv", index=False)

    # Extract Feature Importance (coefficients)
    # after pipeline, get regression model
    reg = model.named_steps['regressor']
    # get encoded feature name
    encoded_features = model.named_steps['preprocessor'] \
                             .named_transformers_['cat'] \
                             .get_feature_names_out(['Location'])
    all_features = list(encoded_features) + numeric_features

    importance = pd.DataFrame({
        "Feature": all_features,
        "Coefficient": reg.coef_
    })
    importance.to_csv("features.csv", index=False)

    # Trained Model is saved in model in Trained
    pickle.dump(model, open("Trained.pkl", "wb"))
    print("\nModel saved as Trained.pkl")

    # Visualization
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, color='blue')
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--')
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Actual vs Predicted House Prices')
    plt.grid(True)
    plt.savefig('prediction_plot.png')
    print("Plot saved as prediction_plot.png")

    # Example Prediction
    print("\nExample Prediction:")
    sample_data = pd.DataFrame({
        'Location': ['Downtown'],
        'Area': [1300],
        'NumberOfRooms': [3]
    })
    predicted_price = model.predict(sample_data)[0]
    print(f"Predicted price: ₹ {predicted_price:,.2f}")

if __name__ == "__main__":
    main()
