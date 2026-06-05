import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def variance_plot(pca):

    explained = pca.explained_variance_ratio_

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=list(range(
                1,
                len(explained)+1
            )),
            y=explained,
            name="Variance"
        )
    )

    fig.update_layout(
        title="Explained Variance Ratio",
        template="plotly_dark"
    )

    return fig


def cumulative_variance_plot(pca):

    cumulative = (
        pca.explained_variance_ratio_
    ).cumsum()

    fig = px.line(
        x=list(range(
            1,
            len(cumulative)+1
        )),
        y=cumulative,
        markers=True,
        title="Cumulative Variance"
    )

    fig.update_layout(
        template="plotly_dark"
    )

    return fig


def pca_scatter(transformed):

    if transformed.shape[1] < 2:
        return None

    df = pd.DataFrame({
        "PC1": transformed[:,0],
        "PC2": transformed[:,1]
    })

    fig = px.scatter(
        df,
        x="PC1",
        y="PC2",
        title="PCA Projection",
        height=650
    )

    fig.update_layout(
        template="plotly_dark"
    )

    return fig


def loadings_heatmap(
    pca,
    feature_names
):

    import plotly.graph_objects as go

    fig = go.Figure(
        data=go.Heatmap(
            z=pca.components_,
            x=feature_names,
            y=[
                f"PC{i+1}"
                for i in range(
                    len(pca.components_)
                )
            ]
        )
    )

    fig.update_layout(
        title="Feature Contributions",
        template="plotly_dark"
    )

    return fig