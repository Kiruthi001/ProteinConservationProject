# scripts/03b_generate_embeddings.py
import torch
from transformers import EsmTokenizer, EsmModel
import numpy as np
from Bio import SeqIO
import os


def generate_embeddings():
    """
    Generates per-residue embeddings for sequences in a FASTA file using ESM2.
    """
    # --- Configuration ---
    MODEL_NAME = "facebook/esm2_t6_8M_UR50D"
    # --- MODIFIED FOR FULL DATASET ---
    INPUT_FASTA = 'data/processed/aligned_kinase.fasta'
    OUTPUT_FILE = 'data/processed/embeddings.npz'
    # ---------------------------------

    print(f"Loading model: {MODEL_NAME}...")
    tokenizer = EsmTokenizer.from_pretrained(MODEL_NAME)
    model = EsmModel.from_pretrained(MODEL_NAME)
    model.eval()

    print(f"Loading sequences from {INPUT_FASTA}...")
    records = list(SeqIO.parse(INPUT_FASTA, 'fasta'))
    sequences = [str(rec.seq).replace('-', '') for rec in records]

    print(f"Generating embeddings for {len(sequences)} sequences...")
    all_embeddings = []

    with torch.no_grad():
        for i, seq in enumerate(sequences):
            inputs = tokenizer(seq, return_tensors="pt", add_special_tokens=False)
            outputs = model(**inputs)
            embeddings = outputs.last_hidden_state.squeeze(0).cpu().numpy()
            all_embeddings.append(embeddings)
            # Print progress update every 100 sequences
            if (i + 1) % 100 == 0:
                print(f"  - Processed {i + 1}/{len(sequences)} sequences")

    print(f"Saving embeddings to {OUTPUT_FILE}...")
    np.savez_compressed(OUTPUT_FILE, embeddings=all_embeddings)

    print("✅ Embeddings for the full dataset generated successfully.")


if __name__ == "__main__":
    generate_embeddings()