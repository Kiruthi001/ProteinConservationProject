# scripts/03_create_labels.py
import numpy as np
import pandas as pd
from Bio import AlignIO
import os


def create_conservation_labels(conservation_threshold=0.8):
    """
    Generates conservation labels from an aligned FASTA file.
    A position is 'conserved' (1) if the most common amino acid
    appears more frequently than the threshold. Otherwise, it's 'non-conserved' (0).
    """
    #aligned_fasta = 'data/processed/aligned_kinase.fasta'
    #labels_csv = 'data/processed/conservation_labels.csv'
    # Change these two lines in the script
    aligned_fasta = 'data/processed/aligned_kinase_small.fasta'
    labels_csv = 'data/processed/conservation_labels_small.csv'
    if not os.path.exists(aligned_fasta):
        print(f"🔥 Error: Aligned file not found at {aligned_fasta}")
        print("Please wait for '02_alignment.py' to finish first.")
        return

    print("🔬 Calculating conservation scores...")

    alignment = AlignIO.read(aligned_fasta, "fasta")

    num_sequences = len(alignment)
    alignment_length = alignment.get_alignment_length()

    conservation_labels = []

    for i in range(alignment_length):
        column = alignment[:, i]
        residues_in_column = list(column.replace('-', ''))

        if not residues_in_column:
            conservation_labels.append(0)
            continue

        unique, counts = np.unique(residues_in_column, return_counts=True)
        most_common_freq = np.max(counts) / len(residues_in_column)

        if most_common_freq >= conservation_threshold:
            conservation_labels.append(1)  # Conserved
        else:
            conservation_labels.append(0)  # Not conserved

    labels_df = pd.DataFrame({'conservation': conservation_labels})
    labels_df.to_csv(labels_csv, index=False)

    print(f"✅ Conservation labels created and saved to {labels_csv}")
    print(f"Total conserved positions: {sum(conservation_labels)}/{alignment_length}")


if __name__ == '__main__':
    create_conservation_labels(conservation_threshold=0.8)