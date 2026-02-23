import streamlit as st
import pickle
import tensorflow as tf
import plotly.graph_objects as go
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Toxic Comment Classifier",
                   page_icon="💬",
                   layout="wide")

@st.cache_resource
def load_saved_model():
    model = load_model("toxic_comment_model.h5")
    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def predict(text, model, vectorizer):
    vec = vectorizer.transform([text]).toarray()
    prob = model.predict(vec)[0][0]
    return prob

def gauge_chart(prob):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "red" if prob > 0.5 else "green"}
        },
        title={'text': "Toxicity Probability (%)"}
    ))
    return fig

def main():
    st.title("💬 Toxic Comment Classifier")

    try:
        model, vectorizer = load_saved_model()

        text = st.text_area("Enter Comment:")

        if st.button("Analyze"):
            if text.strip() == "":
                st.warning("Please enter text")
            else:
                prob = predict(text, model, vectorizer)
                st.plotly_chart(gauge_chart(prob),
                                use_container_width=True)

                if prob > 0.5:
                    st.error(f"Toxic Comment ({prob:.2%})")
                else:
                    st.success(f"Non-Toxic Comment ({prob:.2%})")

    except Exception as e:
        st.error("Model not found. Please train first.")
        st.write(str(e))

if __name__ == "__main__":
    main()
