# House Price Prediction

This project implements a machine learning model to predict house prices based on location, area, and the number of rooms. It uses Python, Pandas, and Scikit-learn for data processing and modeling, and Matplotlib for visualization.

## Project Structure

- `Main_model.py`: The main script that loads data, trains the model, and evaluates it.
- `dataset.csv`: A sample dataset containing house features and prices.
- `requirements.txt`: List of Python dependencies.
- `prediction_plot.png`: Generated plot of Actual vs Predicted prices (created after running the script).

## Setup and Usage

1.  **Install Dependencies**:
    Ensure you have Python installed. Then run:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Model**:
    Execute the training script:
    ```bash
    python Main_model.py
    ```

3.  **Output**:
    - The script will print the Mean Squared Error (MSE) and R^2 score.
    - It will output a sample prediction.
    - A visualization graph will be saved as `prediction_plot.png`.

## Features Used

- **Location**: Categorical (Downtown, Suburb, Rural)
- **Area**: Numerical (Square feet)
- **NumberOfRooms**: Numerical

## Model

The project uses a **Linear Regression** model within a Scikit-learn pipeline that handles:
- **OneHotEncoding** for the categorical 'Location' feature.
- **Passthrough** for numerical features.
