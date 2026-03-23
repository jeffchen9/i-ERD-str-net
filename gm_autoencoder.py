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
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, BatchNormalization, ReLU
import keras


class RSGenerator(keras.utils.Sequence):

    def __init__(self, batch_size: int, rs: np.ndarray, shuffle=False, augment=False):
        super().__init__()
        self.batch_size = batch_size
        self.rs = rs
        self.shuffle = shuffle
        self.augment = augment
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.rs) / self.batch_size))

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        # Generate one batch of data
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch = self.rs[indexes]

        if self.augment:
            # Augment with normal noise to mitigate overfitting
            batch += np.random.normal(0, 0.3, batch.shape)

        return batch, batch

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.rs))

        if self.shuffle:
            np.random.shuffle(self.indexes)


def create_model(hidden_size: int, l2_reg: float) -> tuple[keras.Model, keras.Model]:
    """
    Create the autoencoder model.

    :param hidden_size: the size of the embedding space.
    :param l2_reg: the amount of L2 regularization.
    :return: the full autoencoder model and the encoder model.
    """
    input_size = 110
    encoding_dim = hidden_size

    reg = tf.keras.regularizers.l2(l2_reg)

    # Encoder
    input_data = Input(shape=(input_size,), name="encoder_input")

    encoded = BatchNormalization()(input_data)
    encoded = Dense(96, kernel_regularizer=reg)(encoded)
    encoded = ReLU()(encoded)

    encoded = BatchNormalization()(encoded)
    encoded = Dense(64, kernel_regularizer=reg)(encoded)
    encoded = ReLU()(encoded)

    encoded = BatchNormalization()(encoded)
    encoded = Dense(32, kernel_regularizer=reg)(encoded)
    encoded = ReLU()(encoded)

    encoded = Dense(encoding_dim, name="encoder_output")(encoded)

    # Decoder
    decoded = BatchNormalization()(encoded)
    decoded = Dense(32, kernel_regularizer=reg)(decoded)
    decoded = ReLU()(decoded)

    decoded = BatchNormalization()(decoded)
    decoded = Dense(64, kernel_regularizer=reg)(decoded)
    decoded = ReLU()(decoded)

    decoded = BatchNormalization()(decoded)
    decoded = Dense(96, kernel_regularizer=reg)(decoded)
    decoded = ReLU()(decoded)

    decoded = Dense(input_size, name="decoder_output")(decoded)

    # Autoencoder model
    autoencoder = tf.keras.Model(inputs=input_data, outputs=decoded)

    # Separate encoder model
    encoder = tf.keras.Model(inputs=autoencoder.input,
                             outputs=autoencoder.get_layer("encoder_output").output)

    return autoencoder, encoder


def train(model: keras.Model, train_set: np.ndarray, val_set: np.ndarray, batch_size=1024, lr=0.001) -> None:
    """
    Train the autoencoder model.

    :param model: the autoencoder model.
    :param train_set: the train set, as a size [n, 110] array.
    :param val_set: the validation set, as a size [m, 110] array.
    :param batch_size: the batch size.
    :param lr: the initial learning rate.
    :return: None.
    """
    optim = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=optim, loss="mean_squared_error")
    train_generator = RSGenerator(batch_size, train_set, shuffle=True, augment=True)
    val_generator = RSGenerator(batch_size, val_set, shuffle=False, augment=False)

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",  # Metric to monitor
        factor=0.9,  # Factor by which the learning rate will be reduced
        patience=100,  # Number of epochs with no improvement after which learning rate will be reduced
        verbose=2,  # Verbosity mode
        min_lr=5e-7  # Lower bound on the learning rate
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",  # Monitor the validation loss
        patience=400,  # Number of epochs with no improvement after which training will be stopped
        verbose=2,  # Verbosity mode
        restore_best_weights=True  # Restore the best weights when stopping
    )

    model.fit(train_generator, validation_data=val_generator, callbacks=[reduce_lr, early_stopping],
              epochs=5000, verbose=2)

    # REPLACE WITH OUTPUT LOCATION OF MODEL
    model.save("models/gm_autoencoder.keras")


def get_embeddings(location: str, rs_set: np.ndarray) -> np.ndarray:
    """
    Get the RS embeddings.

    :param location: the location of the model file.
    :param rs_set: the [n, 110] array to get the embeddings from.
    :return: the embeddings as a [n, X] array, where X is the size of the embedding dimension.
    """
    batch_size = 4096
    autoencoder = tf.keras.models.load_model(location)
    encoder = tf.keras.Model(inputs=autoencoder.input,
                             outputs=autoencoder.get_layer("encoder_output").output)
    return encoder.predict(RSGenerator(batch_size, rs_set))


if __name__ == "__main__":
    pass

    # TRAINING CODE
    # Replace with location of training and validation sets here
    # SIZE: [n, 110]

    # train_set = np.load("")
    # val_set = np.load("")
    # autoencoder, encoder = create_model(5, 1e-4)
    # train(autoencoder, train_set, val_set)

    # INFERENCE CODE
    # Replace with location of set here
    # SIZE: [n, 110]

    # rs_set = np.load("")
    # embeddings = get_embeddings("models/gm_autoencoder.keras", rs_set)
