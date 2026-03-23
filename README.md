# i-ERD-str-net

## Overview
This page provides the codes and the trained models for selecting the dataset and training a model to predict SDOF response under strong ground motions.

1. [dnn_model.py](dnn_model.py): This script contains the inference and training code for the i-ERD-str-net model.

2. [dnn_model_creator.py](dnn_model_creator.py): This script contains the code to create the i-ERD-str-net model in Tensorflow.

3. [gm_autoencoder.py](gm_autoencoder.py): This script contains the code to train the ground motion characterization (autoencoder) model and use it to generate a set of embeddings for a given set of response spectra.

4. [latent_sampling.py](latent_sampling.py): This script contains code for max–min dissimilarity sampling, which selects a random, diverse subset _A_ from set _B_.


## Developers
Developed by Jeff Chen (jeff_chen\[at\]berkeley.edu), Oh-Sung Kwon (os.kwon\[at\]utoronto.ca), and Taeyong Kim (tyong.kim\[at\]yonsei.ac.kr).


**Institutions:** University of California, Berkeley; University of Toronto; and Yonsei University

## Reference
Chen, J., Kwon, O.-S., & Kim, T. (2026). Efficient training framework for deep learning–based structural response prediction under strong ground motions, \[_To be filled in upon publication_\].

## Note
This page will be updated whenever new methods are developed.

## Distributing
The code is open source, licensed under the GPL version 3. This means that if you distribute it, original or in modified form, you must also distribute it (including your changes) as open source under the GPL version 3 (or later). See the [LICENSE](LICENSE) file for details.
