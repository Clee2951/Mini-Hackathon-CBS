import csv
from operator import pos
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
OUTPUT = ROOT / "output"

radii = [10, 25, 50, 100, 250, 500, 1000, 2000, 4999]

def calculate_features(window):

    gc_count = window.count("G") + window.count("C")

    cpg_count = window.count("CG")

    gc_pct = 100 * gc_count / len(window)

    cpg_pct = 100 * cpg_count / (len(window) - 1)

    return gc_pct, cpg_pct

def process(split):
    for radius in radii:
        # Load DNA sequences
        with open(DATA / f"{split}_sequences.txt") as f:
            sequences = [line.strip().upper() for line in f]

        # Define input and output file paths
        index_path = DATA / f"{split}_CpG_index.txt"
        output_path = OUTPUT / f"{split}_features_radius{radius}.csv"

        # Initialize row counter
        rows = 0

        # Open the index file and create the output CSV
        with open(index_path) as index, open(output_path, "w", newline="") as out:

            writer = csv.writer(out)

            # Create column headers
            writer.writerow([
                "sequence_id",
                "position",
                "gc_pct",
                "cpg_density_pct"
            ])

            # Iterate through every target CpG
            for line in index:

                # Extract sequence ID and CpG position
                seq_id, pos = map(int, line.split())

                # Retrieve the corresponding DNA sequence
                seq = sequences[seq_id]
            
                # Verify that the target is a CpG
                if seq[pos:pos + 2] != "CG":
                    raise ValueError(
                        f"Expected CG in {split} sequence {seq_id} at {pos}"
                    )

                # Determine window boundaries
                start = max(0, pos - radius)
                end = pos + radius + 1

                # Extract surrounding DNA
                window = seq[start:end]

                # Calculate GC content and CpG density
                gc, cpg = calculate_features(window)

                # Save the calculated features
                writer.writerow([seq_id, pos, gc, cpg])

                # Increment row counter
                rows += 1

        # Print completion message
        print(f"Saved {rows:,} rows to {output_path}")

if __name__ == "__main__":

    OUTPUT.mkdir(exist_ok=True)

    process("train")
    process("test")
    