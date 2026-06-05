from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler
)

def preprocess_data(df, scaler_type):

    numeric_df = df.select_dtypes(
        include=["number"]
    )

    imputer = SimpleImputer(
        strategy="mean"
    )

    X = imputer.fit_transform(
        numeric_df
    )

    if scaler_type == "StandardScaler":

        X = StandardScaler().fit_transform(X)

    elif scaler_type == "MinMaxScaler":

        X = MinMaxScaler().fit_transform(X)

    return X, numeric_df.columns.tolist()