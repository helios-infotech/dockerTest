import streamlit as st
import requests

st.title("Streamlit + FastAPI Example")

st.write("Send request to backend FastAPI:")

a = st.number_input("Number A", value=1)
b = st.number_input("Number B", value=2)

if st.button("Add"):
    try:
        response = requests.get(f"http://backend:8000/add?a={a}&b={b}")
        result = response.json()["result"]
        st.success(f"Result from backend: {result}")
    except Exception as e:
        st.error(f"Error connecting to backend: {e}")
