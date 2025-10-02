# Identifying Conserved Protein Regions via Deep Learning for Rational Drug Design

## 📝 Overview

This project uses deep learning to identify conserved amino acid residues within protein domains. Conserved regions are evolutionarily stable parts of a protein that are often crucial for its structure and function. By accurately predicting these regions in protein families like kinases, we can identify potential targets for rational drug design, aiding in the development of more effective and specific therapeutics.

This repository provides a complete workflow, from data acquisition and preprocessing to model training and evaluation, using two powerful neural network architectures:
* **Convolutional Neural Networks (CNNs):** To capture local patterns and conserved motifs.
* **Long Short-Term Memory (LSTM) Networks:** To understand long-range dependencies and the sequential context of the protein.

---

## ⚙️ How It Works: The Development Concept

The project follows a systematic bioinformatics and machine learning pipeline to transform raw protein sequences into actionable predictions.

#### 1. Data Acquisition
Sequences from a specific protein family (e.g., human protein kinases) are downloaded from the **UniProt** database, which provides a high-quality, curated source of protein data.

#### 2. Multiple Sequence Alignment (MSA)
The downloaded sequences are aligned using **Clustal Omega**. MSA is the most critical step; it arranges the sequences in a grid where columns represent homologous (evolutionarily related) positions. This alignment reveals patterns of conservation and variation.

#### 3. Label Generation
A conservation score is calculated for each column in the alignment. A simple but effective heuristic is used: if a single amino acid appears at a position in a high percentage (e.g., >80%) of the sequences, that position is labeled as **conserved (1)**. Otherwise, it is labeled as **non-conserved (0)**. These labels serve as the ground truth for training our models.

#### 4. Model Training
The aligned sequences (features) and conservation labels (targets) are fed into two deep learning models:
* The **CNN** slides filters (kernels) across the sequence to learn short, spatially-related patterns, like a specific 5-residue motif that is always conserved.
* The **Bidirectional LSTM** processes the sequence in both forward and reverse directions, allowing it to learn the context of each amino acid based on its neighbors, both near and far.

Regularization techniques like **Dropout**, **Batch Normalization**, and **L2 regularization** are used to prevent overfitting and help the models generalize to new, unseen protein sequences.

---

## 📁 Folder Structure
ProteinConservationProject/
├── data/
│   ├── raw/                # Raw downloaded FASTA files
│   └── processed/          # Aligned sequences and conservation labels
├── results/                # Saved models, training histories, and plots
├── scripts/                # All Python scripts for the workflow
└── README.md               # This file

---

## 🛠️ Setup and Installation

#### Prerequisites
* Python 3.9+
* [Clustal Omega](http://www.clustal.org/omega/) (must be installed and accessible from the command line)

#### Installation Steps
1.  **Clone the repository** (or download the project files).
2.  **Navigate to the project directory:**
    ```bash
    cd ProteinConservationProject
    ```
3.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On macOS/Linux
    .\venv\Scripts\activate    # On Windows
    ```
4.  **Install the required Python libraries:**
    ```bash
    pip install -r requirements.txt
    ```

---

## 🚀 Usage: Step-by-Step Workflow

Execute the scripts from the main project directory in the following order.

1.  **Download Data:**
    ```bash
    python scripts/01_download_data.py
    ```
2.  **Align Sequences (This will take a very long time):**
    ```bash
    python scripts/02_alignment.py
    ```
3.  **Create Conservation Labels:**
    ```bash
    python scripts/03_create_labels.py
    ```
4.  **Train the Models:**
    ```bash
    python scripts/04_train_cnn_model.py
    python scripts/ml_lstm_conservation.py
    ```
5.  **Test and Evaluate (Optional):**
    ```bash
    python scripts/05_test_cnn_model.py
    python scripts/06_test_lstm_model.py
    python scripts/07_evaluate_models.py
    python scripts/08_compare_cnn_lstm.py
    ```

---

## 💻 Technologies Used
* **Python**
* **TensorFlow / Keras** for deep learning models
* **Biopython** for sequence manipulation
* **Scikit-learn** for data splitting and evaluation
* **NumPy** & **Pandas** for data handling
* **Matplotlib** for plotting results
* **Clustal Omega** for Multiple Sequence Alignment


Deep Learning for Protein Conservation Prediction in Rational Drug Design
An end-to-end bioinformatics pipeline that uses deep learning and state-of-the-art protein language models to predict functionally critical conserved regions in protein sequences. The project culminates in an interactive web application for real-time prediction.

🎯 Project Overview
The identification of conserved residues in protein families is a cornerstone of molecular biology and rational drug design. These evolutionarily stable regions often form the functional core of a protein, such as an enzyme's active site or a critical structural motif. Targeting these sites with drugs is a highly effective therapeutic strategy.

This project implements a complete workflow to automate the prediction of these conserved regions. It leverages two powerful deep learning architectures and was significantly upgraded from a baseline model to a state-of-the-art system.

Baseline Model: A CNN and LSTM trained on simple one-hot encoded protein sequences.

Advanced Model (Development Update): The same architectures trained on rich, contextual embeddings from the ESM2 protein language model, leading to a significant improvement in the model's biochemical understanding and predictive power.

The final, best-performing model is deployed in a user-friendly Streamlit web application.

🔬 The Workflow: From Sequence to Prediction
The project follows a systematic pipeline that transforms raw biological data into intelligent predictions.

Data Acquisition (01_download_data.py)

Fetches thousands of human protein kinase sequences from the UniProt database.

Multiple Sequence Alignment (02_alignment.py)

Uses the powerful Clustal Omega tool to perform a Multiple Sequence Alignment (MSA). This crucial step aligns homologous residues into columns, revealing patterns of conservation.

Label Generation (03_create_labels.py)

Analyzes the MSA. If a residue in a column is present in >80% of the sequences, it is labeled as conserved (1); otherwise, it is non-conserved (0). This creates our ground truth.

Feature Engineering (The "Big Upgrade") (03b_generate_embeddings.py)

Processes the aligned sequences through the ESM2 protein language model. This converts each sequence from a simple string of letters into a high-dimensional "embedding"—a rich numerical representation that captures deep biochemical and contextual information.

Model Training (04_train_cnn_model.py, ml_lstm_conservation.py)

The embeddings (features) and conservation labels (targets) are used to train a Convolutional Neural Network (CNN). The model learns to map the rich features to the conservation labels.

Interactive Application (app.py)

The best-trained model is loaded into a Streamlit web application. This app allows a user to input any protein sequence, and it will generate and display a plot of the predicted conserved regions in real time.

📁 Project Structure
ProteinConservationProject/
├── data/
│   ├── raw/                # Raw downloaded FASTA files
│   └── processed/          # Aligned sequences, labels, and embeddings
├── results/                # Saved models, training histories, and plots
├── scripts/                # All Python scripts for the workflow
├── .venv/                  # Virtual environment folder
├── app.py                  # The Streamlit web application script
├── requirements.txt        # List of Python dependencies
└── README.md               # This file


🛠️ Setup and Installation
Prerequisites
Python 3.9+

Clustal Omega: Must be installed on the system and accessible from the command line.

Step-by-Step Installation
Clone this repository:

git clone <repository-url>
cd ProteinConservationProject


Create and activate a Python virtual environment:

python -m venv venv
# On Windows
.\venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate


Install the required libraries:

pip install -r requirements.txt


🚀 How to Run the Project
All commands should be run from the main ProteinConservationProject directory.

1. Run the Data Processing Pipeline
This will take a very long time, especially the alignment and embedding generation. It is best to run it overnight.

# Download the raw data
python scripts/01_download_data.py

# Perform the Multiple Sequence Alignment (very slow)
python scripts/02_alignment.py

# Generate the conservation labels
python scripts/03_create_labels.py

# Generate the ESM2 embeddings (very slow)
python scripts/03b_generate_embeddings.py


2. Train the Models
Once the data is processed, you can train the models.

# Train the CNN on the new embeddings
python scripts/04_train_cnn_model.py

# (Optional) Train the LSTM on the new embeddings
python scripts/ml_lstm_conservation.py


3. Launch the Interactive Web App
This is the final step to use the trained model.

streamlit run app.py


A new tab will open in your web browser with the application running.