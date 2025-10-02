import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt
from Bio import SeqIO

# --- Configuration (using the small file for testing) ---
MODEL_PATH = 'results/cnn_conservation_model.h5'
TEST_SEQUENCE_FILE = 'data/processed/aligned_kinase_small.fasta'
SEQUENCE_INDEX_TO_TEST = 0 # Test the first sequence
MAX_SEQ_LENGTH = None

alphabet = 'ACDEFGHIKLMNPQRSTVWY-'
char_to_int = {char: i for i, char in enumerate(alphabet)}

def one_hot_encode_single(sequence, char_map):
    integer_encoded = [char_map.get(char, len(alphabet) - 1) for char in sequence]
    onehot = np.zeros((len(integer_encoded), len(char_map)))
    for i, integer in enumerate(integer_encoded):
        onehot[i, integer] = 1
    return onehot

print(f"🔬 Loading model from {MODEL_PATH}...")
model = tf.keras.models.load_model(MODEL_PATH)
MAX_SEQ_LENGTH = model.input_shape[1]

print(f"🧬 Loading test sequence from {TEST_SEQUENCE_FILE}...")
records = list(SeqIO.parse(TEST_SEQUENCE_FILE, 'fasta'))
test_record = records[SEQUENCE_INDEX_TO_TEST]
test_seq = str(test_record.seq)

encoded_seq = one_hot_encode_single(test_seq, char_to_int)
padded_seq = pad_sequences([encoded_seq], maxlen=MAX_SEQ_LENGTH, padding='post', dtype='float32')

print("🧠 Predicting conservation...")
prediction = model.predict(padded_seq)
conservation_scores = prediction[0].flatten()

print("📊 Plotting results...")
plt.figure(figsize=(20, 6))
plt.bar(range(len(conservation_scores)), conservation_scores)
plt.title(f'CNN Predicted Conservation for: {test_record.id}')
plt.xlabel('Residue Position')
plt.ylabel('Conservation Score')
plt.savefig('results/cnn_predicted_conservation.png')
print("✅ CNN prediction plot saved to results folder.")
plt.close()




'''# scripts/05_test_cnn_model.py
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# --- Configuration ---
# Use the new model trained on embeddings
MODEL_PATH = 'results/cnn_conservation_model_embeddings.h5'
# Use the pre-generated embeddings for our test data
EMBEDDINGS_PATH = 'data/processed/embeddings.npz'
# Use the original aligned fasta to get sequence ID and length
FASTA_PATH = 'data/processed/aligned_kinase.fasta'
SEQUENCE_INDEX_TO_TEST = 10 # Test the 11th sequence

print(f"🔬 Loading model from {MODEL_PATH}...")
model = tf.keras.models.load_model(MODEL_PATH)

print(f"🧬 Loading test data...")
embeddings_data = np.load(EMBEDDINGS_PATH, allow_pickle=True)
embeddings = embeddings_data['embeddings']

# We need to re-align the test embedding with gaps to match the model's input shape
from Bio import SeqIO
sequences = [str(rec.seq) for rec in SeqIO.parse(FASTA_PATH, 'fasta')]
seq_id = list(SeqIO.parse(FASTA_PATH, 'fasta'))[SEQUENCE_INDEX_TO_TEST].id

embedding_dim = embeddings[0].shape[1]
aligned_length = len(sequences[0])
test_seq_aligned = sequences[SEQUENCE_INDEX_TO_TEST]
test_emb_original = embeddings[SEQUENCE_INDEX_TO_TEST]

realigned_emb = np.zeros((aligned_length, embedding_dim))
emb_idx = 0
for j, amino_acid in enumerate(test_seq_aligned):
    if amino_acid != '-':
        if emb_idx < len(test_emb_original):
            realigned_emb[j] = test_emb_original[emb_idx]
            emb_idx += 1
            
# The input for prediction needs a "batch" dimension
X_test = np.expand_dims(realigned_emb, axis=0)

print("🧠 Predicting conservation...")
prediction = model.predict(X_test)
conservation_scores = prediction[0].flatten()

print("📊 Plotting results...")
plt.figure(figsize=(20, 6))
plt.bar(range(len(conservation_scores)), conservation_scores)
plt.title(f'CNN (Embeddings) Predicted Conservation for: {seq_id}')
plt.xlabel('Residue Position')
plt.ylabel('Conservation Score')
plt.savefig('results/cnn_predicted_conservation_embeddings.png')
print("✅ CNN prediction plot saved to results folder.")
plt.close()'''