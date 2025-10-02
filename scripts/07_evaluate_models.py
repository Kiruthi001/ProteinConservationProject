import numpy as np
import pandas as pd
import tensorflow as tf
from Bio import SeqIO
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing.sequence import pad_sequences

print("Loading and preparing test data...")
aligned_fasta = 'data/processed/aligned_kinase_small.fasta'
labels_csv = 'data/processed/conservation_labels_small.csv'

records = list(SeqIO.parse(aligned_fasta, 'fasta'))
sequences = [str(rec.seq) for rec in records]
labels = pd.read_csv(labels_csv)['conservation'].values

alphabet = 'ACDEFGHIKLMNPQRSTVWY-'
char_to_int = {char: i for i, char in enumerate(alphabet)}

def one_hot_encode(sequences, char_to_int_map):
    encoded_sequences = []
    for seq in sequences:
        integer_encoded = [char_to_int_map.get(char, len(alphabet) - 1) for char in seq]
        onehot = np.zeros((len(integer_encoded), len(char_to_int_map)))
        for i, integer in enumerate(integer_encoded):
            onehot[i, integer] = 1
        encoded_sequences.append(onehot)
    return encoded_sequences

X = one_hot_encode(sequences, char_to_int)
X_padded = pad_sequences(X, padding='post', dtype='float32')
y = np.tile(labels, (X_padded.shape[0], 1)).reshape(X_padded.shape[0], X_padded.shape[1], 1)

_, X_test, _, y_test = train_test_split(X_padded, y, test_size=0.2, random_state=42)

print("Loading trained models...")
cnn_model = tf.keras.models.load_model('results/cnn_conservation_model.h5')
lstm_model = tf.keras.models.load_model('results/lstm_conservation_model.h5')

print("\n--- 📈 Evaluating CNN Model ---")
y_pred_cnn_prob = cnn_model.predict(X_test)
y_pred_cnn = (y_pred_cnn_prob > 0.5).astype(int)
print(classification_report(y_test.flatten(), y_pred_cnn.flatten(), target_names=['Non-conserved', 'Conserved']))

print("\n--- 📈 Evaluating LSTM Model ---")
y_pred_lstm_prob = lstm_model.predict(X_test)
y_pred_lstm = (y_pred_lstm_prob > 0.5).astype(int)
print(classification_report(y_test.flatten(), y_pred_lstm.flatten(), target_names=['Non-conserved', 'Conserved']))

print("✅ Evaluation complete.")

'''# scripts/07_evaluate_models.py (Updated for Embeddings)
import numpy as np
import pandas as pd
import tensorflow as tf
from Bio import SeqIO
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# --- 1. Load Pre-Generated Data ---
print("Loading pre-generated embeddings and labels...")
# Load the embeddings created by the ESM2 model
embeddings_data = np.load('data/processed/embeddings.npz', allow_pickle=True)
embeddings = embeddings_data['embeddings']

# Load the original aligned sequences to know where the gaps were
aligned_fasta = 'data/processed/aligned_kinase.fasta'
sequences = [str(rec.seq) for rec in SeqIO.parse(aligned_fasta, 'fasta')]

# Load the conservation labels
labels_csv = 'data/processed/conservation_labels.csv'
labels = pd.read_csv(labels_csv)['conservation'].values

# --- 2. Re-align Embeddings with Gaps ---
print("Re-aligning embeddings with sequence gaps...")
embedding_dim = embeddings[0].shape[1]
aligned_length = len(sequences[0])
realigned_embeddings = []

for i, seq in enumerate(sequences):
    realigned_emb = np.zeros((aligned_length, embedding_dim))
    original_emb = embeddings[i]
    emb_idx = 0
    for j, amino_acid in enumerate(seq):
        if amino_acid != '-':
            if emb_idx < len(original_emb):
                realigned_emb[j] = original_emb[emb_idx]
                emb_idx += 1
    realigned_embeddings.append(realigned_emb)

# Convert to a single NumPy array
X = np.array(realigned_embeddings)

# Prepare labels
y = np.tile(labels, (X.shape[0], 1))
y = y.reshape(y.shape[0], y.shape[1], 1)

# Split data to get the same test set as used during training
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Test data shapes: X_test: {X_test.shape}, y_test: {y_test.shape}")


# --- 3. Load Trained Models ---
print("Loading trained models (versions trained on embeddings)...")
# Load the NEW models that were trained on the embeddings data
cnn_model = tf.keras.models.load_model('results/cnn_conservation_model_embeddings.h5')
lstm_model = tf.keras.models.load_model('results/lstm_conservation_model_embeddings.h5')


# --- 4. Evaluate Models ---
print("\n--- 📈 Evaluating CNN Model (Embeddings) ---")
y_pred_cnn_prob = cnn_model.predict(X_test)
y_pred_cnn = (y_pred_cnn_prob > 0.5).astype(int)
print(classification_report(y_test.flatten(), y_pred_cnn.flatten(), target_names=['Non-conserved', 'Conserved'], zero_division=0))

print("\n--- 📈 Evaluating LSTM Model (Embeddings) ---")
y_pred_lstm_prob = lstm_model.predict(X_test)
y_pred_lstm = (y_pred_lstm_prob > 0.5).astype(int)
print(classification_report(y_test.flatten(), y_pred_lstm.flatten(), target_names=['Non-conserved', 'Conserved'], zero_division=0))

print("✅ Evaluation complete.")'''