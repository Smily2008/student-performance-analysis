from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
)

with open(ROOT / "assets" / "style.css") as css_file:
    st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)

st.title("🎓 Student Performance Prediction")
st.write("Predict student outcomes and explore the factors that affect academic performance.")

col1, col2, col3 = st.columns(3)
with col1:
    st.info("**1 · Student Details**\nEnter student and academic information.")
with col2:
    st.success("**2 · Performance Prediction**\nGenerate a predicted final score.")
with col3:
    st.warning("**3 · Performance Analysis**\nView trends and insights from the dataset.")

st.divider()
st.subheader("How it works")
st.markdown("""
1. Review or enter student information.
2. The model combines attendance, study habits, prior scores, and assignments.
3. View the predicted score and a simple performance category.
""")
