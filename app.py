# app.py
import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import torch
from transformers import EsmTokenizer, EsmModel
import re


# --- MODEL LOADING (Cached for efficiency) ---

# This function loads your trained TensorFlow model and is cached so it only runs once
@st.cache_resource
def load_tf_model():
    print("Loading TensorFlow model...")
    # Make sure this path is correct for your project
    model = tf.keras.models.load_model('results/cnn_conservation_model_embeddings.h5')
    return model


# This function loads the ESM2 model and tokenizer and is also cached
@st.cache_resource
def load_esm_model():
    print("Loading ESM2 model...")
    tokenizer = EsmTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
    model = EsmModel.from_pretrained("facebook/esm2_t6_8M_UR50D")
    model.eval()
    return tokenizer, model


# Load the models
tf_model = load_tf_model()
esm_tokenizer, esm_model = load_esm_model()

# Get the required input length from the loaded model's architecture
REQUIRED_LENGTH = tf_model.input_shape[1]
EMBEDDING_DIM = tf_model.input_shape[2]


# --- PREDICTION FUNCTION ---

def predict_conservation(sequence):
    # Clean the input sequence (remove non-alphabetic characters, convert to upper)
    sequence = re.sub(r'[^A-Z]', '', sequence.upper())

    if not sequence:
        return None

    # Generate embedding for the new sequence
    with torch.no_grad():
        inputs = esm_tokenizer(sequence, return_tensors="pt", add_special_tokens=False)
        outputs = esm_model(**inputs)
        embedding = outputs.last_hidden_state.squeeze(0).cpu().numpy()

    # Pad or truncate the embedding to the length the model was trained on
    padded_embedding = np.zeros((REQUIRED_LENGTH, EMBEDDING_DIM))
    seq_len = min(len(embedding), REQUIRED_LENGTH)
    padded_embedding[:seq_len] = embedding[:seq_len]

    # Reshape for the model and predict
    X_test = np.expand_dims(padded_embedding, axis=0)
    prediction = tf_model.predict(X_test)
    return prediction[0].flatten()


# --- STREAMLIT USER INTERFACE ---

st.set_page_config(layout="wide")
st.title("🧬 Protein Conservation Predictor")
st.write(
    "Enter a protein sequence below to predict its conserved regions. This app uses a CNN model trained on ESM2 protein embeddings.")

# Provide a default example sequence
default_sequence = """>sp|P04637|P53_HUMAN Cellular tumor antigen p53
MVEAEPWPLDSEVQNQEECLSLVRKFLYQRLMRGAFRNFTLAVDEITEYIKDADESLQRFLSF
STQKMSEGEVPYCKNYFRKSLFLGLVMYVAKKRMYPTLQSFLGRRLCFKYIEAGGFRKLHFLF
VYKLF"""

sequence_input = st.text_area("Protein Sequence (FASTA format or plain text)", default_sequence, height=250)

if st.button("Predict Conservation"):
    with st.spinner("Analyzing sequence and making prediction..."):
        conservation_scores = predict_conservation(sequence_input)

        if conservation_scores is not None:
            st.subheader("Prediction Results")

            # Create a Matplotlib plot
            fig, ax = plt.subplots(figsize=(15, 4))
            ax.bar(range(len(conservation_scores)), conservation_scores, color='skyblue')
            ax.set_title('Predicted Conservation Score per Residue')
            ax.set_xlabel('Residue Position')
            ax.set_ylabel('Conservation Score')
            ax.set_ylim(0, 1)
            ax.grid(axis='y', linestyle='--', alpha=0.7)

            # Display the plot in Streamlit
            st.pyplot(fig)
        else:
            st.error("Please enter a valid protein sequence.")
