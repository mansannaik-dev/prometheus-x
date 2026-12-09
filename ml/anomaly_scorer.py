
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class NearestNeighborAnomalyScorer:
    """
    Compare image patches against normal memory-bank features.

    Uses cosine distance:
    distance = 1 - cosine similarity
    """

    def __init__(self, memory_bank_path):

        self.memory_bank_path = Path(memory_bank_path)

        if not self.memory_bank_path.exists():
            raise FileNotFoundError(
                f"Memory bank not found: {self.memory_bank_path}"
            )

        checkpoint = torch.load(
            self.memory_bank_path,
            map_location="cpu",
            weights_only=True,
        )

        self.memory_bank = checkpoint["memory_bank"].float()

        # Normalize memory-bank features
        self.memory_bank = F.normalize(
            self.memory_bank,
            p=2,
            dim=1,
        )

        self.feature_dimension = self.memory_bank.shape[1]

        print("Memory bank loaded:", self.memory_bank.shape)

    def score_patches(self, patches, chunk_size=256):
        """
        Calculate nearest-neighbor cosine distance
        for every input patch.

        Chunking keeps CPU memory usage manageable.
        """

        if patches.ndim != 2:
            raise ValueError(
                "Patches must have shape [number_of_patches, feature_dimension]."
            )

        if patches.shape[1] != self.feature_dimension:
            raise ValueError(
                f"Expected feature dimension {self.feature_dimension}, "
                f"received {patches.shape[1]}."
            )

        patches = F.normalize(
            patches.float(),
            p=2,
            dim=1,
        )

        patch_scores = []

        with torch.no_grad():

            for start in range(0, patches.shape[0], chunk_size):

                patch_chunk = patches[start:start + chunk_size]

                # Cosine similarity against every normal memory feature
                similarities = torch.mm(
                    patch_chunk,
                    self.memory_bank.T,
                )

                # Highest similarity = nearest normal neighbor
                best_similarity = similarities.max(dim=1).values

                # Convert similarity into anomaly distance
                distances = 1.0 - best_similarity

                patch_scores.append(distances)

        return torch.cat(patch_scores, dim=0)


if __name__ == "__main__":

    memory_path = (
        PROJECT_ROOT
        / "models"
        / "bottle_memory_bank.pt"
    )

    scorer = NearestNeighborAnomalyScorer(memory_path)

    # Generate sample patches for testing
    sample_patches = torch.randn(100, 192)

    scores = scorer.score_patches(sample_patches)

    print("=" * 55)
    print("PROMETHEUS-X | ANOMALY SCORING TEST")
    print("=" * 55)

    print("Input patches:", sample_patches.shape)
    print("Output scores:", scores.shape)
    print("Minimum score:", round(scores.min().item(), 6))
    print("Maximum score:", round(scores.max().item(), 6))
    print("Average score:", round(scores.mean().item(), 6))

    print("\nAnomaly scoring test completed.")
    print("=" * 55)
