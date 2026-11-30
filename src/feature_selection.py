
# Import matplotlib with non-GUI backend
import matplotlib
matplotlib.use("Agg")

# Import pandas for data handling
import pandas as pd

# Import numpy for numerical operations
import numpy as np

# Import Path to create folders
from pathlib import Path

# Import matplotlib for visualization
import matplotlib.pyplot as plt

# Import seaborn for heatmap
import seaborn as sns

# Import train_test_split
from sklearn.model_selection import train_test_split

# Import Random Forest Regressor
from sklearn.ensemble import RandomForestRegressor

# Import RFE
from sklearn.feature_selection import RFE

# Import preprocessing function
from src.preprocessing import create_preprocessor

# Import feature engineering function
from src.feature_engineering import create_features


# Main feature selection function
def perform_feature_selection(df):

    df = df.copy()

    # Convert column names into lowercase
    df.columns = df.columns.str.lower()

    # Remove duplicate records
    df = df.drop_duplicates()

    # Create new features
    df = create_features(df)

    # Define target column
    target = "addiction_level"

    # Remove unwanted columns
    drop_columns = [
        target,
        "name",
        "user_id",
        "id",
        "location"
    ]

    # Create independent variables
    X = df.drop(
        columns=[
            col for col in drop_columns
            if col in df.columns
        ]
    )

    # Create dependent variable
    y = df[target]

    # Create reports folder
    Path("reports/feature_selection").mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------
    # 1. CORRELATION ANALYSIS
    # --------------------------------

    numeric_X = X.select_dtypes(include="number")

    correlation_data = numeric_X.copy()
    correlation_data[target] = y

    correlation_matrix = correlation_data.corr()

    target_correlation = (
        correlation_matrix[target]
        .drop(target)
        .sort_values(key=abs, ascending=False)
    )

    # Save correlation values
    target_correlation.to_csv(
        "reports/feature_selection/correlation_results.csv"
    )

    # Plot correlation heatmap
    plt.figure(figsize=(14, 10))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(
        "reports/feature_selection/correlation_heatmap.png"
    )

    plt.close()

    # --------------------------------
    # 2. RANDOM FOREST FEATURE IMPORTANCE
    # --------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Create preprocessing pipeline
    preprocessor = create_preprocessor(X_train)

    # Transform training data
    X_train_transformed = preprocessor.fit_transform(X_train)

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Create Random Forest model
    rf_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=1
    )

    # Train Random Forest model
    rf_model.fit(
        X_train_transformed,
        y_train
    )

    # Extract feature importance values
    importance_values = rf_model.feature_importances_

    # Create feature importance dataframe
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    # Sort features by importance
    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    # Save feature importance results
    importance_df.to_csv(
        "reports/feature_selection/random_forest_importance.csv",
        index=False
    )

    # Plot top 15 important features
    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance_df.head(15),
        x="Importance",
        y="Feature"
    )

    plt.title("Random Forest Feature Importance")
    plt.tight_layout()

    plt.savefig(
        "reports/feature_selection/random_forest_importance.png"
    )

    plt.close()

    # --------------------------------
    # 3. RECURSIVE FEATURE ELIMINATION
    # --------------------------------

    rfe = RFE(
        estimator=RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=1
        ),
        n_features_to_select=max(
            1,
            min(10, X_train_transformed.shape[1])
        )
    )

    # Fit RFE using transformed training data
    rfe.fit(
        X_train_transformed,
        y_train
    )

    # Create RFE results dataframe
    rfe_df = pd.DataFrame({
        "Feature": feature_names,
        "Selected": rfe.support_,
        "Ranking": rfe.ranking_
    })

    # Sort by ranking
    rfe_df = rfe_df.sort_values(
        by="Ranking"
    )

    # Save RFE results
    rfe_df.to_csv(
        "reports/feature_selection/rfe_results.csv",
        index=False
    )

    # Get selected feature names
    selected_features = rfe_df.loc[
        rfe_df["Selected"],
        "Feature"
    ].tolist()

    print("\nSelected Features using RFE:")

    for feature in selected_features:
        print(feature)

    return (
        target_correlation,
        importance_df,
        rfe_df,
        selected_features
    )


# Execute when this file is run directly
if __name__ == "__main__":

    # Load dataset
    df = pd.read_csv(
        "data/phone_addiction_dataset.csv"
    )

    # Perform feature selection
    correlation, importance, rfe_results, selected = (
        perform_feature_selection(df)
    )

    print("\nCORRELATION RESULTS")
    print(correlation)

    print("\nRANDOM FOREST FEATURE IMPORTANCE")
    print(importance.head(15).to_string(index=False))

    print("\nRFE RESULTS")
    print(rfe_results.to_string(index=False))

    print("\nFeature selection completed successfully!")
