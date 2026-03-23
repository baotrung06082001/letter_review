import plotly.graph_objects as go
import plotly.io as pio

positions = {'BS': [-3, 0], 'RIS': [0, 3], 'Eve': [35, -2], 'User1': [53, 0], 'User2': [48.5, 2.6], 'User3': [48.5, -2.6]}
colors = ['red', 'blue', 'orange', 'yellow', 'green', 'purple']
markers = ['square', 'diamond', 'star', 'circle', 'circle', 'circle']

fig = go.Figure()

for i, (label, (x, y)) in enumerate(positions.items()):
    fig.add_trace(go.Scatter(x=[x], y=[y], mode='markers', name=label,
                             marker=dict(size=10, symbol=markers[i], color=colors[i], line=dict(width=3, color='black')),
                             hovertemplate=f'<b>{label}</b><br>X: %{{x:.0f}} m<br>Y: %{{y:.0f}} m<extra></extra>'))

fig.update_layout(
    title=dict(text=" BS, RIS, Eve, User Positions", x=0.5),
    xaxis_title="X (m)", yaxis_title="Y (m)",
    showlegend=True, legend=dict(orientation='v', yanchor='top', y=0.99, xanchor='left', x=1.02),

    plot_bgcolor='white', margin=dict(l=60, r=180, t=100, b=60)
)

fig.update_xaxes(range=[-6, 56], gridwidth=1.5, gridcolor='#E0E0E0', minor_ticks='outside')
fig.update_yaxes(range=[-3.5, 6.5], gridwidth=1.5, gridcolor='#E0E0E0', minor_ticks='outside')

fig.update_layout(xaxis=dict(constrain='domain'), yaxis=dict(scaleanchor='x', scaleratio=1))

fig.show()  # Interactive
# pio.write_image(fig, 'positions_fixed.png')  # PNG
