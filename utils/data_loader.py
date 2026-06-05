import pandas as pd

from sklearn.datasets import (
    load_iris,
    load_wine,
    load_breast_cancer
)

def load_dataset(choice, uploaded_file):

    if choice == "Iris":
        return load_iris(as_frame=True).frame

    elif choice == "Wine":
        return load_wine(as_frame=True).frame

    elif choice == "Breast Cancer":
        return load_breast_cancer(as_frame=True).frame

    elif uploaded_file is not None:
        return pd.read_csv(uploaded_file)

    return None 