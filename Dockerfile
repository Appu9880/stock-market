# Use official Python image
FROM python:3.10

# Set working directory
WORKDIR /app

# Copy project files
COPY . /app

# Upgrade pip
RUN pip install --upgrade pip

# Install required dependencies
RUN pip install \
    numpy==1.26.4 \
    pandas==2.2.3 \
    tensorflow==2.15.0 \
    streamlit \
    yfinance \
    scikit-learn \
    plotly \
    pyyaml \
    streamlit-authenticator

# Expose Streamlit port
EXPOSE 8501

# Streamlit configuration
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Run the Streamlit app
CMD ["streamlit", "run", "app.py"]