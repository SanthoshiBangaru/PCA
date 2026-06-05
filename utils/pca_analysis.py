from sklearn.decomposition import PCA

def run_pca(
    X,
    n_components
):

    pca = PCA(
        n_components=n_components
    )

    transformed = pca.fit_transform(X)

    return (
        pca,
        transformed
    )