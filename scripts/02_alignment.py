# scripts/02_alignment.py
import subprocess
import os

def align_sequences():
    """
    Aligns sequences using Clustal Omega.
    """
    # Relative paths are best practice. They are relative to the main project folder.
    raw_fasta = 'data/raw/kinase_sequences.fasta'
    aligned_fasta = 'data/processed/aligned_kinase.fasta'

   # raw_fasta = 'data/raw/kinase_sequences_small.fasta'
    #aligned_fasta = 'data/processed/aligned_kinase_small.fasta'


    if not os.path.exists(raw_fasta):
        print(f"🔥 Error: Input file not found at {raw_fasta}")
        print("Please make sure you have downloaded the data and are in the main project folder.")
        return

    print("⚙️ Starting Multiple Sequence Alignment with Clustal Omega...")
    print("This will take a very long time.")

    command = [
        'clustalo',
        '-i', raw_fasta,
        '-o', aligned_fasta,
        '--force',
        '-v'
    ]

    try:
        subprocess.run(command, check=True)
        print(f"✅ Alignment complete. Output saved to {aligned_fasta}")

    except FileNotFoundError:
        print("🔥 Error: 'clustalo' command not found.")
        print("Please make sure Clustal Omega is installed and in your system's PATH.")
    except subprocess.CalledProcessError as e:
        print(f"🔥 An error occurred during alignment: {e}")

if __name__ == '__main__':
    align_sequences()