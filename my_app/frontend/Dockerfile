FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Expose port 8100 instead of 8501
EXPOSE 8100

# Run Streamlit on port 8100
CMD ["streamlit", "run", "app.py", "--server.port=8100", "--server.address=0.0.0.0"]
