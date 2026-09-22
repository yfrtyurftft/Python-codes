import plotly.graph_objects as go

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=[1,2,3,4],
        y=[2,4,5,8],
        mode='markers'
    )
)