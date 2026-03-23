# Source code for Efficient training framework for deep learning–based
# structural response prediction under strong ground motions
# Copyright (C) 2026  Jeff Chen, Oh-Sung Kwon & Taeyong Kim
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import numpy as np


def max_min_dissimilarity_sampling(data: np.ndarray, subset_size: int, batch_size=512) -> np.ndarray:
    """
    Select samples from set of points while maximizing diversity in the form of pairwise distance.

    :param data: the embeddings.
    :param subset_size: the number of points to select.
    :param batch_size: the batch size.
    :return: the selected indices.
    """
    num_samples = data.shape[0]

    # Initialize an empty list to store the selected indices
    selected_indices = []

    # Choose first index randomly
    first_index = np.random.choice(num_samples)
    selected_indices.append(first_index)

    while len(selected_indices) < subset_size:
        # Choose a random batch
        batch_indices = np.random.choice(num_samples, size=batch_size, replace=False)
        batch_distances = np.zeros(batch_size)

        # Calculate minimum distances from each point in the batch to the selected samples
        for i, idx in enumerate(batch_indices):
            if idx not in selected_indices:
                distances_to_selected = np.linalg.norm(data[selected_indices] - data[idx], axis=1)
                batch_distances[i] = np.min(distances_to_selected)

        # Find the point with the maximum minimum distance in the batch and add to selected_indices
        selected_indices.append(batch_indices[np.argmax(batch_distances)])

    return np.array(selected_indices)


if __name__ == "__main__":
    # REPLACE WITH EMBEDDINGS FROM AUTOENCODER HERE
    # Note: sample embeddings are embeddings for the (1,499 ground motions) * (76 scale factors) described
    # in Chen et al. (2026).
    embeddings = np.load("data/sample_embeddings.npy")
    indices = max_min_dissimilarity_sampling(embeddings, 50)
    # Do something with indices here
