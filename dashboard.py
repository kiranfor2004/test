# dashboard.py

import pandas as pd
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess
from dash import Dash, dcc, html, Input, Output
from plotly.subplots import make_subplots
import plotly.graph_objs as go
from io import StringIO
import re

# -------------------------------
# Load and Clean Data
# -------------------------------
try:
    with open('Latest file.csv', 'r') as f:
        content = f.read()
except FileNotFoundError:
    print("❌ Error: 'Latest file.csv' not found.")
    exit()

# Extract rows using regex (date pattern)
lines = re.findall(r'\d{2}-\d{2}-\d{4},\d{2}:\d{2}:\d{2},[\d.,]+', content)

if not lines:
    print("❌ No valid data found.")
    exit()

# Convert to DataFrame
df = pd.read_csv(StringIO('\n'.join(lines)), header=None)
df.columns = [
    'date', 'time',
    'open', 'high', 'low', 'close', 'Volume',
    'vix_open', 'vix_high', 'vix_low', 'vix_close'
]

# Clean close price
df['close'] = pd.to_numeric(df['close'], errors='coerce')
df.dropna(subset=['close'], inplace=True)

# Create Datetime
df['Datetime'] = pd.to_datetime(df['date'] + ' ' + df['time'], format='%d-%m-%Y %H:%M:%S')
df['Date'] = df['Datetime'].dt.strftime('%d-%m-%Y')
df['TimeOnly'] = df['Datetime'].dt.strftime('%H:%M')

# Sort by time
df.sort_values('Datetime', inplace=True)

# Get unique dates
available_dates = sorted(df['Date'].unique())

# -------------------------------
# Create Dash App
# -------------------------------
app = Dash(__name__)
app.title = "LOWESS + RSI Dashboard"

app.layout = html.Div([
    html.H1("📊 LOWESS + RSI Dashboard", style={'textAlign': 'center'}),
    
    dcc.Dropdown(
        id='date-dropdown',
        options=[{'label': d, 'value': d} for d in available_dates],
        value=available_dates[0] if available_dates else None,
        style={'width': '50%', 'margin': '10px auto'}
    ),

    dcc.Graph(id='charts')
])

# -------------------------------
# Update Charts
# -------------------------------
@app.callback(
    Output('charts', 'figure'),
    Input('date-dropdown', 'value')
)
def update_chart(selected_date):
    if not selected_date:
        return go.Figure()

    df_day = df[df['Date'] == selected_date].copy()
    df_day.sort_values('Datetime', inplace=True)

    # Calculate RSI (14-period)
    delta = df_day['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df_day['RSI'] = 100 - (100 / (1 + rs))

    # Calculate LOWESS
    x = np.arange(len(df_day))
    df_day['LOWESS'] = lowess(df_day['close'], x, frac=0.1, it=3)[:, 1]
    residuals = df_day['close'] - df_day['LOWESS']
    rolling_std = pd.Series(residuals).rolling(20, center=True).std()

    # Bands
    df_day['Upper1'] = df_day['LOWESS'] + 1.0 * rolling_std
    df_day['Upper2'] = df_day['LOWESS'] + 2.0 * rolling_std
    df_day['Lower1'] = df_day['LOWESS'] - 1.0 * rolling_std
    df_day['Lower2'] = df_day['LOWESS'] - 2.0 * rolling_std

    # Create subplot
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=('Price & LOWESS Channel', 'RSI (14)')
    )

    # Top: Price + LOWESS
    fig.add_trace(go.Scatter(x=df_day['TimeOnly'], y=df_day['close'], name='Price', line=dict(color='blue')), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_day['TimeOnly'], y=df_day['LOWESS'], name='LOWESS', line=dict(color='orange')), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_day['TimeOnly'], y=df_day['Upper1'], name='Upper Band 1', line=dict(dash='dot')), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_day['TimeOnly'], y=df_day['Upper2'], name='Upper Band 2', line=dict(dash='dash')), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_day['TimeOnly'], y=df_day['Lower1'], name='Lower Band 1', line=dict(dash='dot')), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_day['TimeOnly'], y=df_day['Lower2'], name='Lower Band 2', line=dict(dash='dash')), row=1, col=1)

    # Bottom: RSI
    fig.add_trace(go.Scatter(x=df_day['TimeOnly'], y=df_day['RSI'], name='RSI', line=dict(color='purple')), row=2, col=1)
    fig.add_hline(y=70, line=dict(color='red', dash='dash'), row=2, col=1)
    fig.add_hline(y=30, line=dict(color='green', dash='dash'), row=2, col=1)

    fig.update_layout(hovermode='x unified', height=700)
    return fig


# -------------------------------
# Run Server
# -------------------------------
if __name__ == '__main__':
    app.run(debug=False, port=8050)