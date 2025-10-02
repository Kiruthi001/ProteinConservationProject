import numpy as np
import matplotlib.pyplot as plt

cnn_history_data = np.load('results/cnn_history.npz', allow_pickle=True)
cnn_history = cnn_history_data['history'].item()

lstm_history_data = np.load('results/lstm_history.npz', allow_pickle=True)
lstm_history = lstm_history_data['history'].item()

# Plot Accuracy
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(cnn_history['accuracy'], label='CNN Train Acc')
plt.plot(cnn_history['val_accuracy'], label='CNN Val Acc')
plt.plot(lstm_history['accuracy'], label='LSTM Train Acc')
plt.plot(lstm_history['val_accuracy'], label='LSTM Val Acc')
plt.title('Model Accuracy Comparison')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(cnn_history['loss'], label='CNN Train Loss')
plt.plot(cnn_history['val_loss'], label='CNN Val Loss')
plt.plot(lstm_history['loss'], label='LSTM Train Loss')
plt.plot(lstm_history['val_loss'], label='LSTM Val Loss')
plt.title('Model Loss Comparison')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('results/model_comparison.png')
print("✅ Comparison plot saved to results folder.")
plt.close()
'''# scripts/08_compare_cnn_lstm.py
import numpy as np
import matplotlib.pyplot as plt

# Load the new history files from the embedding-based training
cnn_history_data = np.load('results/cnn_history_embeddings.npz', allow_pickle=True)
cnn_history = cnn_history_data['history'].item()

lstm_history_data = np.load('results/lstm_history_embeddings.npz', allow_pickle=True)
lstm_history = lstm_history_data['history'].item()

# Plot Accuracy
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(cnn_history['accuracy'], label='CNN Train Acc')
plt.plot(cnn_history['val_accuracy'], label='CNN Val Acc')
plt.plot(lstm_history['accuracy'], label='LSTM Train Acc')
plt.plot(lstm_history['val_accuracy'], label='LSTM Val Acc')
plt.title('Model Accuracy (Embeddings)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(cnn_history['loss'], label='CNN Train Loss')
plt.plot(cnn_history['val_loss'], label='CNN Val Loss')
plt.plot(lstm_history['loss'], label='LSTM Train Loss')
plt.plot(lstm_history['val_loss'], label='LSTM Val Loss')
plt.title('Model Loss (Embeddings)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('results/model_comparison_embeddings.png')
print("✅ Comparison plot saved to results folder.")
plt.close()'''