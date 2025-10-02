# scripts/04_train_cnn_model.py
import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, BatchNormalization, Activation, Dropout, Dense
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- 1. Data Loading and Preprocessing ---
print("Loading data for CNN...")
#aligned_fasta = 'data/processed/aligned_kinase.fasta'
#labels_csv = 'data/processed/conservation_labels.csv'
# Change these two lines
aligned_fasta = 'data/processed/aligned_kinase_small.fasta'
labels_csv = 'data/processed/conservation_labels_small.csv'
# Load sequences and labels
records = list(SeqIO.parse(aligned_fasta, 'fasta'))
sequences = [str(rec.seq) for rec in records]
labels = pd.read_csv(labels_csv)['conservation'].values

# Define the amino acid alphabet (including gap character)
alphabet = 'ACDEFGHIKLMNPQRSTVWY-'
char_to_int = {char: i for i, char in enumerate(alphabet)}


# One-hot encode sequences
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

# Pad sequences to ensure they all have the same length
X_padded = pad_sequences(X, padding='post', dtype='float32')

# Reshape labels to match model output (one label per position for all sequences)
y = np.tile(labels, (X_padded.shape[0], 1))
y = y.reshape(y.shape[0], y.shape[1], 1)

# Split data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X_padded, y, test_size=0.2, random_state=42)
print(f"Data shapes: X_train: {X_train.shape}, y_train: {y_train.shape}")

# --- 2. Build CNN Model ---
print("Building CNN model...")
seq_length = X_train.shape[1]
alphabet_size = X_train.shape[2]

model = Sequential([
    Conv1D(64, kernel_size=7, padding='same', kernel_regularizer=l2(0.001), input_shape=(seq_length, alphabet_size)),
    BatchNormalization(),
    Activation('relu'),
    Dropout(0.5),

    Conv1D(128, kernel_size=5, padding='same', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Activation('relu'),
    Dropout(0.5),

    # Output layer: a 1x1 convolution makes a per-position prediction
    Conv1D(1, kernel_size=1, activation='sigmoid', padding='same')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# --- 3. Train Model ---
print("Training CNN model...")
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
model.save('results/cnn_conservation_model.h5')
np.savez('results/cnn_history.npz', history=history.history)
print("✅ CNN training complete.")







'''# scripts/04_train_cnn_model.py (Updated for Full Embeddings)
import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, BatchNormalization, Activation, Dropout, Input
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping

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
# This is a crucial step to match the embeddings (no gaps) with the labels (with gaps).
# We insert zero-vectors into the embeddings wherever there was a gap.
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

# Split data
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data shapes: X_train: {X_train.shape}, y_train: {y_train.shape}")

# --- 3. Build CNN Model (with updated input shape) ---
print("Building CNN model...")
seq_length = X_train.shape[1]
embedding_dimension = X_train.shape[2] 

model = Sequential([
    # The input shape now reflects the new embedding dimension from ESM2
    Input(shape=(seq_length, embedding_dimension)),
    Conv1D(64, kernel_size=7, padding='same', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Activation('relu'),
    Dropout(0.5),
    Conv1D(128, kernel_size=5, padding='same', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Activation('relu'),
    Dropout(0.5),
    Conv1D(1, kernel_size=1, activation='sigmoid', padding='same')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# --- 4. Train Model ---
print("Training CNN model on embeddings...")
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
# Save with a new name to avoid overwriting the old model
model.save('results/cnn_conservation_model_embeddings.h5')
np.savez('results/cnn_history_embeddings.npz', history=history.history)
print("✅ CNN training on embeddings complete.")'''