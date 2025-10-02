# scripts/ml_lstm_conservation.py
import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Bidirectional, LSTM, TimeDistributed, Dense
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- 1. Data Loading and Preprocessing ---
print("Loading data for LSTM...")
# Using the small data files for this test run
#aligned_fasta = 'data/processed/aligned_kinase.fasta'
#labels_csv = 'data/processed/conservation_labels.csv'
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
y = np.tile(labels, (X_padded.shape[0], 1))
y = y.reshape(y.shape[0], y.shape[1], 1)

X_train, X_val, y_train, y_val = train_test_split(X_padded, y, test_size=0.2, random_state=42)
print(f"Data shapes: X_train: {X_train.shape}, y_train: {y_train.shape}")

# --- 2. Build LSTM Model ---
print("Building LSTM model...")
seq_length = X_train.shape[1]
alphabet_size = X_train.shape[2]

model = Sequential([
    Bidirectional(LSTM(64, return_sequences=True, dropout=0.3, recurrent_dropout=0.3, kernel_regularizer=l2(0.001)),
                  input_shape=(seq_length, alphabet_size)),
    TimeDistributed(Dense(1, activation='sigmoid'))
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# --- 3. Train Model ---
print("Training LSTM model...")
early_stopper = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_val, y_val),
    callbacks=[early_stopper]
)

# --- 4. Save Results ---
print("Saving model and history...")
model.save('results/lstm_conservation_model.h5')
np.savez('results/lstm_history.npz', history=history.history)
print("✅ LSTM training complete.")

'''# scripts/ml_lstm_conservation.py (Updated for Full Embeddings)
import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Bidirectional, LSTM, TimeDistributed, Dense, Input
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping

# --- 1. Load Pre-Generated Data ---
print("Loading pre-generated embeddings and labels for LSTM...")
embeddings_data = np.load('data/processed/embeddings.npz', allow_pickle=True)
embeddings = embeddings_data['embeddings']

aligned_fasta = 'data/processed/aligned_kinase.fasta'
sequences = [str(rec.seq) for rec in SeqIO.parse(aligned_fasta, 'fasta')]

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

X = np.array(realigned_embeddings)
y = np.tile(labels, (X.shape[0], 1))
y = y.reshape(y.shape[0], y.shape[1], 1)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data shapes: X_train: {X_train.shape}, y_train: {y_train.shape}")

# --- 3. Build LSTM Model (with updated input shape) ---
print("Building LSTM model...")
seq_length = X_train.shape[1]
embedding_dimension = X_train.shape[2]

model = Sequential([
    # The input shape now reflects the new embedding dimension from ESM2
    Input(shape=(seq_length, embedding_dimension)),
    Bidirectional(LSTM(64, return_sequences=True, dropout=0.3, recurrent_dropout=0.3, kernel_regularizer=l2(0.001))),
    TimeDistributed(Dense(1, activation='sigmoid'))
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# --- 4. Train Model ---
print("Training LSTM model on embeddings...")
early_stopper = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_val, y_val),
    callbacks=[early_stopper]
)

# --- 5. Save Results ---
print("Saving model and history...")
# Save with a new name
model.save('results/lstm_conservation_model_embeddings.h5')
np.savez('results/lstm_history_embeddings.npz', history=history.history)
print("✅ LSTM training on embeddings complete.")'''