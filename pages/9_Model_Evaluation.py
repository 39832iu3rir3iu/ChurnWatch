
import streamlit as st

st.set_page_config(
    page_title="Model Evaluation | ChurnWatch",
    page_icon="📊",
    layout="wide"
)

st.title("Model Evaluation")
st.warning(
    "Machine Learning evaluation is temporarily unavailable."
)

st.write(
    "The Windows Application Control policy is blocking "
    "a Scikit-learn compiled component."
)

st.info(
    "The ML environment needs to be approved or repaired "
    "before model evaluation can run."
)
