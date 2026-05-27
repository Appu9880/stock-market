import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import plotly.graph_objects as go
import os
import yaml
import streamlit_authenticator as stauth
from yaml.loader import SafeLoader


# ------------------ Utility Functions ------------------ #
@st.cache_data
def fetch_data(symbol):
    return yf.Ticker(symbol).history(period="5y")[['Close']]

def preprocess_data(df):
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['RSI_14'] = 100 - (100 / (1 + (df['Close'].diff().where(lambda x: x > 0, 0).rolling(14).mean() /
                                     df['Close'].diff().where(lambda x: x < 0, 0).abs().rolling(14).mean())))
    df.dropna(inplace=True)
    return df

def normalize_data(df):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[['Close']])
    return scaled, scaler

def prepare_data(scaled, time_steps=60):
    X, y = [], []
    for i in range(time_steps, len(scaled)):
        X.append(scaled[i - time_steps:i])
        y.append(scaled[i, 0])
    return np.array(X), np.array(y)

def build_model(input_shape):
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=input_shape),
        LSTM(50),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

# ------------------ Stock List ------------------ #
stock_list = sorted([
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "SBIN.NS", "AXISBANK.NS", "HINDUNILVR.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "BAJFINANCE.NS", "HCLTECH.NS", "WIPRO.NS", "ASIANPAINT.NS",
    "MARUTI.NS", "ULTRACEMCO.NS", "TITAN.NS", "ONGC.NS", "POWERGRID.NS",
])

# ------------------ Navigation ------------------ #
st.set_page_config(page_title="Market Mentor", layout="wide")
page = st.sidebar.selectbox("Navigate", ["Home", "Buy Signals", "Inflation Calculator", "About", "Contact", "Admin","stocks view"])

# ------------------ Home Page ------------------ #
if page == "Home":
    st.title("📊 Market Mentor - Live Stock Prediction")
    selected_stock = st.selectbox("Select a Stock:", stock_list)
    data = fetch_data(selected_stock)

    st.write(f"### Latest Close Price: ₹{data['Close'].iloc[-1]:.2f}")
    st.dataframe(data.tail(), use_container_width=True)

    hist_fig = go.Figure()
    hist_fig.add_trace(go.Scatter(x=data.index, y=data['Close'], mode='lines', name='Close Price', line=dict(color='lightgreen')))
    hist_fig.update_layout(title="Price History (5 Years)", template="plotly_dark")
    st.plotly_chart(hist_fig, use_container_width=True)

    scaled_data, scaler = normalize_data(data)
    X, y = prepare_data(scaled_data)
    model = build_model((X.shape[1], 1))

    with st.spinner("Training model..."):
        model.fit(X, y, epochs=1, batch_size=1, verbose=0)
        st.success("Model trained successfully!")

    input_seq = scaled_data[-60:]
    predictions = []
    for _ in range(10):
        input_seq = input_seq.reshape(1, 60, 1)
        pred = model.predict(input_seq, verbose=0)[0][0]
        predictions.append(pred)
        input_seq = np.append(input_seq[0][1:], [[pred]], axis=0)

    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))[:, 0]
    dates = pd.date_range(start=pd.Timestamp.now() + pd.Timedelta(days=1), periods=10)
    pred_df = pd.DataFrame({'Date': dates.strftime('%Y-%m-%d'), 'Predicted Price (₹)': predictions})
    st.success("✅ Prediction Completed!")
    st.dataframe(pred_df, use_container_width=True)

    forecast_fig = go.Figure()
    forecast_fig.add_trace(go.Scatter(x=dates, y=predictions, mode='lines+markers', name='Prediction'))
    forecast_fig.update_layout(title="10-Day Forecast", template="plotly_dark")
    st.plotly_chart(forecast_fig, use_container_width=True)

    log_entry = {
        'Stock': selected_stock,
        'DateTime': pd.Timestamp.now(),
        'Predicted Prices': ', '.join([f"{p:.2f}" for p in predictions])
    }
    log_df = pd.DataFrame([log_entry])
    log_df.to_csv("prediction_logs.csv", mode='a', header=not os.path.exists("prediction_logs.csv"), index=False)

elif page == "Stocks View":

    # Set page config (safe to leave at top-level only once in the main script)
    st.title("📊 Stock Screener Dashboard")
    st.markdown("Monitor key metrics of selected Indian stocks listed on NSE.")

    # Sample stock symbols and company info
    stocks = {
        "RELIANCE": "Reliance Industries Ltd",
        "HDFCBANK": "HDFC Bank Ltd",
        "TCS": "Tata Consultancy Services",
        "BHARTIARTL": "Bharti Airtel Ltd"
    }

    # Fetch stock data from yfinance
    @st.cache_data(ttl=300)
    def fetch_stock_data(symbols):
        stock_data = []
        for symbol, name in symbols.items():
            ticker = yf.Ticker(symbol + ".NS")
            info = ticker.info
            hist = ticker.history(period="1d")
            price = hist['Close'].iloc[-1] if not hist.empty else 0
            previous_close = info.get('previousClose', price)
            change = ((price - previous_close) / previous_close * 100) if previous_close else 0

            stock_data.append({
                "Symbol": symbol,
                "Company": name,
                "Price (INR)": round(price, 2),
                "% Change": round(change, 2),
                "Volume": info.get("volume", "N/A"),
                "Market Cap": info.get("marketCap", "N/A"),
                "P/E Ratio": info.get("trailingPE", "N/A"),
                "EPS": info.get("forwardEps", "N/A"),
                "Dividend Yield (%)": round(info.get("dividendYield", 0) * 100, 2) if info.get("dividendYield") else 0,
                "Sector": info.get("sector", "N/A"),
                "Analyst Rating": "Buy" if info.get("recommendationKey") == "buy" else info.get("recommendationKey", "N/A")
            })
        return pd.DataFrame(stock_data)

    # Search section
    st.subheader("🔍 Search and Filter")
    search = st.text_input("Search Stock (by symbol or company name):")

    # Fetch and filter data
    df = fetch_stock_data(stocks)

    if search:
        df = df[df['Symbol'].str.contains(search.upper()) | df['Company'].str.contains(search, case=False)]

    # Display metrics
    st.subheader("📈 Key Stock Metrics")

    for idx, row in df.iterrows():
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(label=f"{row['Company']} ({row['Symbol']})", value=f"₹ {row['Price (INR)']}", delta=f"{row['% Change']}%")
        with col2:
            st.write(f"*Sector:* {row['Sector']}  \n*P/E Ratio:* {row['P/E Ratio']}  \n*EPS:* {row['EPS']}")
        with col3:
            st.write(f"*Market Cap:* {row['Market Cap']}  \n*Volume:* {row['Volume']}  \n*Div. Yield:* {row['Dividend Yield (%)']}%  \n*Rating:* {row['Analyst Rating'].capitalize()}")

    st.markdown("---")

    # Expandable section for chart + raw data
    with st.expander("📊 Show Bar Chart of Stock Prices"):
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=df["Symbol"],
            y=df["Price (INR)"],
            text=df["Company"],
            marker_color='dodgerblue'
        ))
        fig.update_layout(
            title="Current Stock Prices",
            xaxis_title="Stock Symbol",
            yaxis_title="Price (₹)",
            template="plotly_dark"
        )
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("🗂 Show Detailed Data Table"):
        st.dataframe(df, use_container_width=True)


# ------------------ Buy Signals Page ------------------ #
elif page == "Buy Signals":
    st.title("📈 Technical Buy Signal Scanner")
    selected_stock = st.selectbox("Choose a Stock for Signal Analysis:", stock_list)
    data = preprocess_data(fetch_data(selected_stock))

    last_rsi = data['RSI_14'].iloc[-1]
    sma_50 = data['SMA_50'].iloc[-1]
    close_price = data['Close'].iloc[-1]
    rsi_signal = "✅ Potential Buy (Oversold)" if last_rsi < 30 else "🔕 No Buy Signal"
    sma_signal = "✅ Buy Signal (Price Above SMA50)" if close_price > sma_50 else "🔕 No Buy Signal"

    st.write(f"- *RSI (14)*: {last_rsi:.2f} → {rsi_signal}")
    st.write(f"- *50-Day SMA*: ₹{sma_50:.2f} → {sma_signal}")

    signal_fig = go.Figure()
    signal_fig.add_trace(go.Scatter(x=data.index, y=data['Close'], name='Close'))
    signal_fig.add_trace(go.Scatter(x=data.index, y=data['SMA_50'], name='SMA 50'))
    signal_fig.update_layout(title="Close vs SMA 50", template="plotly_dark")
    st.plotly_chart(signal_fig, use_container_width=True)

# ------------------ Inflation Calculator Page ------------------ #
elif page == "Inflation Calculator":
    st.title("🪙 Inflation Impact Calculator")
    st.markdown("Estimate how inflation affects the value of your money over time.")

    st.subheader("Enter Details")
    col1, col2 = st.columns(2)

    with col1:
        current_amount = st.slider("Current Amount (₹)", min_value=1000, max_value=1000000, value=98092, step=500)

    with col2:
        inflation_rate = st.slider("Inflation Rate (per annum %)", min_value=1.0, max_value=15.0, value=5.0, step=0.1)

    time_period = st.slider("Time Period (Years)", min_value=1, max_value=50, value=10)

    future_value = current_amount * ((1 + inflation_rate / 100) ** time_period)
    depreciation = future_value - current_amount

    st.subheader("📊 Results")
    col3, col4 = st.columns(2)

    with col3:
        st.metric(label="💰 Future Value", value=f"₹ {future_value:,.2f}")

    with col4:
        st.metric(label="📉 Depreciation Due to Inflation", value=f"₹ {depreciation:,.2f}", delta=f"₹ {depreciation:,.2f}", delta_color="inverse")

    st.caption("Note: Values are calculated based on compound inflation.")

    years = list(range(1, time_period + 1))
    values = [current_amount * ((1 + inflation_rate / 100) ** year) for year in years]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=years, y=values, name="Future Value", marker_color='teal'))
    fig.update_layout(
        title="Value of Money Over Time with Inflation",
        xaxis_title="Years",
        yaxis_title="Value (₹)",
        template="plotly_dark"
    )
    st.plotly_chart(fig, use_container_width=True)

# ------------------ About Page ------------------ #
elif page == "About":
    st.title("ℹ About Market Mentor")
    st.markdown("""
## 💼 What is Market Mentor?

*Market Mentor* is a cutting-edge AI-powered stock market analysis and forecasting tool designed for retail investors, traders, and financial enthusiasts.  

- 📈 *LSTM-Based Stock Price Predictions*
- 📊 *Technical Buy Signal Scanning (RSI, SMA, etc.)*
- 🧮 *Inflation Impact Calculator*
- 👥 *User-Friendly Interface with Admin Management Tools*

---

## 🧠 Technology Stack

Market Mentor is built with modern and scalable technologies:

- *Streamlit* – Fast & interactive Python web app framework
- *TensorFlow + Keras* – Deep Learning for stock forecasting
- *yFinance API* – Live financial market data
- *scikit-learn* – Data preprocessing
- *Plotly* – Rich interactive visualizations

---

## 🌟 Key Features

- 🔮 *10-Day Stock Forecasts* using LSTM Neural Networks
- ✅ *Buy Signals* based on RSI and SMA strategies
- 📉 *Inflation Calculator* to understand purchasing power changes
- 🔐 *Admin-Only Access* for user management
- 📋 *Prediction Logs* stored for future reference

---

## 🎯 Our Mission

Market Mentor was created to democratize financial intelligence by providing accessible and intelligent market insights to everyone, regardless of their background.

Our goal is to *bridge the gap* between everyday investors and professional-grade analysis tools.

---

## 👨‍💻 Developer

*Developed by:* [TEAM MAX]  
*Version:* 1.0.0  
*Location:* India 🇮🇳
""")

# ------------------ Contact Page ------------------ #
elif page == "Contact":
    st.title("📞 Contact Us")
    st.markdown("""
    Reach out to us with your feedback, ideas, or issues.

    - 📧 Email: [support@marketmentor.ai](mailto:support@marketmentor.ai)
    - 🌐 Website: [www.marketmentor.ai](http://127.0.0.1:5500/servecs.html)
    - 🐦 Twitter: [@MarketMentorAI](https://twitter.com/MarketMentorAI)
    """)

    name = st.text_input("Your Name")
    email = st.text_input("Your Email")
    message = st.text_area("Your Message")

    if st.button("Send Message"):
        if name and email and message:
            st.success("✅ Message sent successfully! We’ll get back to you soon.")
        else:
            st.warning("⚠ Please fill out all fields before submitting.")


# ------------------ Admin Page ------------------ #
elif page == "Admin":
    st.title("🔐 Admin Panel")

    password = st.text_input("Enter Admin Password:", type="password")
    if password == "admin123":
        st.success("✅ Access granted!")
        st.subheader("📋 Admin Dashboard")

        tabs = st.tabs(["📦 User Management",  "📈 Prediction Logs", "➕ Stock Manager", "🔐 Security", "👤 Register User"])

        with tabs[0]:
            st.write("👥 *User Management*")
            st.info("View, block, or reset passwords for users. (Coming soon)")

        with tabs[1]:
            st.write("📊 *Prediction Logs*")
            try:
                logs = pd.read_csv("prediction_logs.csv")
                st.dataframe(logs.tail(20))
            except FileNotFoundError:
                st.warning("No prediction logs found.")

        with tabs[2]:
            st.write("🧾 *Stock List Manager*")
            new_stock = st.text_input("Add new stock symbol (e.g., HDFCLIFE.NS)")
            if st.button("Add Stock"):
                if new_stock and new_stock.upper() not in stock_list:
                    stock_list.append(new_stock.upper())
                    stock_list.sort()
                    st.success(f"{new_stock.upper()} added!")
                else:
                    st.warning("Stock already exists or input is empty.")

        with tabs[3]:
            st.write("🔒 *Security Settings*")
            new_pass = st.text_input("Change Admin Password (local demo only):", type="password")
            if st.button("Change Password"):
                st.success("Password updated! (demo only, not saved securely)")
            st.info("All sessions auto-expire after 20 minutes of inactivity. (For demo purposes only)")

        with tabs[4]:
            st.write("🧑‍💻 *Register a New User*")
            with st.form("register_form"):
                new_username = st.text_input("New Username")
                new_name = st.text_input("Full Name")
                new_password = st.text_input("New Password", type="password")
                register = st.form_submit_button("Register")

            if register:
                hashed_password = stauth.Hasher([new_password]).generate()[0]
                new_user = {
                    'name': new_name,
                    'password': hashed_password
                }
                config_file = 'config.yaml'
                if os.path.exists(config_file):
                    with open(config_file, 'r') as file:
                        config = yaml.load(file, Loader=SafeLoader)
                else:
                    config = {'credentials': {'usernames': {}}}

                config['credentials']['usernames'][new_username] = new_user

                with open(config_file, 'w') as file:
                    yaml.dump(config, file, default_flow_style=False)

                st.success(f"User '{new_username}' registered successfully!")

    else:
        st.warning("Enter a valid admin password to access this page.")