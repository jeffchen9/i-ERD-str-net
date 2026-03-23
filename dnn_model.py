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
import keras
import typing
from abc import ABC, abstractmethod
import dnn_model_creator


def augment(hyst: np.ndarray) -> np.ndarray:
    """
    Augment hysteretic input with random flips and shifts.

    :param hyst: the hysteretic input.
    :return: the augmented hysteretic input.
    """

    # Put zero padding
    zero_padding = np.zeros([np.random.randint(1, 80 * 0.2), 2, 1])
    if np.random.uniform() < 0.5:
        tmp_hyst = np.r_[hyst, zero_padding]
        hyst = tmp_hyst[len(zero_padding):,]

    else:
        tmp_hyst = np.r_[zero_padding, hyst]
        hyst = tmp_hyst[:80,]

    # Vertical flip (upside down)
    if np.random.uniform() < 0.5:
        hyst = hyst.reshape(80, 2)
        hyst = np.flip(hyst, axis=0)
        hyst = hyst.reshape(80, 2, 1)

    return hyst


class Transformer:
    def __init__(self, hyst: np.ndarray, rs: np.ndarray, eq_info: np.ndarray, gm_peak_info: np.ndarray,
                 augment=False, reg=False, std=0.1, has_output=True):
        self.hyst = hyst.astype(np.float32)
        self.rs = np.log(rs).astype(np.float32)
        self.eq_info = eq_info.astype(np.float32)
        self.gm_peak_info = np.log(gm_peak_info).astype(np.float32)
        self.augment = augment
        self.reg = reg
        self.std = std
        self.has_output = has_output

    def transform(self, subset: np.ndarray) -> typing.Tuple:
        GM_IDs = subset[:, 0].astype(int)
        SDOF_R_IDs = subset[:, 1].astype(int)

        target_hyst_input = self.hyst[SDOF_R_IDs - 1, :]
        target_input_rs = self.rs[GM_IDs]
        target_input_eq_info = self.eq_info[GM_IDs]
        target_input_gm_peak_info = self.gm_peak_info[GM_IDs]

        # In form [GM_ID, SDOF_R_ID, Scale Factor, Response] OR [GM_ID, SDOF_R_ID, Scale Factor]
        if subset.shape[1] == 4 or (subset.shape[1] == 3 and not self.has_output):
            SFs = subset[:, 2]
            target_input_rs += SFs[:, np.newaxis]
            target_input_gm_peak_info += SFs[:, np.newaxis]

        # Add random noise to the RS
        if self.reg:
            target_input_rs += np.random.normal(loc=0, scale=self.std, size=target_input_rs.shape)

        # Add augmentation to hysteretic input
        if self.augment:
            for i in range(len(target_hyst_input)):
                target_hyst_input[i] = augment(target_hyst_input[i])

        # In form [GM_ID, SDOF_R_ID] or [GM_ID, SDOF_R_ID, Scale Factor]
        if subset.shape[1] == 2 or (subset.shape[1] == 3 and not self.has_output):
            return target_hyst_input, target_input_gm_peak_info, target_input_eq_info, target_input_rs

        assert self.has_output
        target_output = subset[:, -1]  # Assume np.log applied already
        return (target_hyst_input, target_input_gm_peak_info, target_input_eq_info, target_input_rs), target_output


class Dataloader(keras.utils.Sequence, ABC):

    def __init__(self, transformer: Transformer, batch_size: int, train_set: np.ndarray, shuffle: bool):
        super().__init__()
        self.transformer = transformer
        self.batch_size = batch_size
        self.train_set = train_set.astype(np.float32)
        self.train_set[:, -1] = np.log(self.train_set[:, -1])

        if train_set.shape[1] == 4:
            self.train_set[:, 2] = np.log(self.train_set[:, 2])

        self.indices = None
        self.shuffle = shuffle

    @abstractmethod
    def on_epoch_end(self) -> None:
        pass

    def __getitem__(self, index) -> typing.Tuple:
        # Generate one batch of data
        indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        return self.transformer.transform(self.train_set[indices])


class PopulationDataloader(Dataloader):
    """
    Represents a dataloader that uses the full training set for each epoch.
    """

    def __init__(self, transformer: Transformer, batch_size: int, train_set: np.ndarray, shuffle=False):
        """
        Create the dataloader.

        :param transformer: the transformer.
        :param batch_size: the batch size.
        :param train_set: the set to use, as a numpy array.
        :param shuffle: whether to shuffle after each epoch or not.
        """
        super().__init__(transformer, batch_size, train_set, shuffle)
        self.on_epoch_end()

    def on_epoch_end(self) -> None:
        self.indices = np.arange(len(self.train_set))

        # Shuffle indices randomly if training
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.train_set) / self.batch_size))


class RandomDataloader(Dataloader):
    """
    Represents a dataloader that randomly takes a subset of the train set for each epoch.
    """

    def __init__(self, transformer: Transformer, batch_size: int, train_set: np.ndarray, epoch_size: int):
        """
        Create the dataloader.

        :param transformer: the transformer.
        :param batch_size: the batch size.
        :param train_set: the set to use, as a numpy array.
        :param epoch_size: number of data points to use per epoch.
        """
        super().__init__(transformer, batch_size, train_set, False)
        self.epoch_size = epoch_size
        self.on_epoch_end()

    def on_epoch_end(self) -> None:
        self.indices = np.random.choice(np.arange(len(self.train_set)), size=self.epoch_size)

    def __len__(self) -> int:
        return int(np.ceil(self.epoch_size / self.batch_size))


def model_pred(model: keras.Model, dataloader: Dataloader, verbose=1):
    """
    Predict peak responses using model

    :param model: i-ERD-str-net model.
    :param dataloader: the dataloader.
    :param verbose: whether to show additional debugging information.
    :return: array of peak responses, units of m.
    """
    return np.exp(model.predict(dataloader, batch_size=dataloader.batch_size, verbose=verbose).flatten())


def model_train(model: keras.Model, train_loader: Dataloader, val_loader: Dataloader,
                optimizer: keras.optimizers.Optimizer, n_epochs: int, verbose=1, callbacks=None) -> typing.Tuple[
    np.ndarray, np.ndarray, np.ndarray]:
    """
    Train the model.

    :param model: i-ERD-str-net model.
    :param train_loader: the training dataloader.
    :param val_loader: the validation dataloader.
    :param optimizer: the optimizer.
    :param n_epochs: the number of epochs.
    :param verbose: whether to show additional debugging information.
    :param callbacks: callbacks such like EarlyStopping.
    :return: the train MSE loss, the train MAE loss, and the validation MSE loss, respectively.
    """

    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])

    # Train the model
    history = model.fit(train_loader, validation_data=val_loader, epochs=n_epochs, verbose=verbose, callbacks=callbacks)

    # Get metrics
    mse_loss = history.history["loss"]
    mae_loss = history.history["mae"]
    val_mse_loss = history.history["val_loss"]

    # This code is used if there is early stopping and restore_best_weights=True
    # best_epoch = np.argmin(val_loss) + 1
    #
    # mse_loss = mse_loss[:best_epoch]
    # mae_loss = mae_loss[:best_epoch]
    # val_mse_loss = val_mse_loss[:best_epoch]

    return mse_loss, mae_loss, val_mse_loss


if __name__ == "__main__":
    # Load files
    # [n, 80, 2, 1] -> [n, :, 0, 0] for displacement, [n, :, 1, 0] for corresponding force
    hyst = np.load("data/hyst.npy")
    # [n, 110] -> [RS for 110 different periods]
    rs = np.load("data/rs.npy")
    # [n, 7] -> [M, R, soil type as size-five one-hot vector]
    eq_info = np.load("eq_info.npy")
    # [n, 3] -> [PGA, PGV, PGD]
    gm_peak_info = np.load("gm_peak_info.npy")

    # TRAIN
    train_model = dnn_model_creator.create_model()

    # Note: For size reasons, 1% subsets of the train and validation sets are provided for exemplification
    # [n, 4] -> [GM_ID, SDOF_R_ID, scale factor, response]
    train_set = np.load("data/train_set.npy")
    # [n, 4] -> [GM_ID, SDOF_R_ID, scale factor, response]
    val_set = np.load("data/val_set.npy")

    transformer = Transformer(hyst, rs, eq_info, gm_peak_info, True, True, 0.1, True)
    train_loader = RandomDataloader(transformer, 512, train_set, 1000000)
    transformer = Transformer(hyst, rs, eq_info, gm_peak_info, False, False, 0, True)
    val_loader = PopulationDataloader(transformer, 4096, val_set)

    # Run training
    mse_loss, mae_loss, val_mse_loss = model_train(train_model, train_loader, val_loader,
                                                   tf.keras.optimizers.Adam(learning_rate=0.001), 400)

    # INFERENCE
    inference_model = tf.keras.Model("models/i-ERD-str-net.keras")

    # Note: For size reasons, a 0.1% subset of the test set is provided for exemplification
    # [n, 4] -> [GM_ID, SDOF_R_ID, scale factor, response]
    test_set = np.load("data/test_set.npy")

    transformer = Transformer(hyst, rs, eq_info, gm_peak_info, False, False, 0, True)
    test_loader = PopulationDataloader(transformer, 4096, test_set)

    # Run inference
    pred = model_pred(inference_model, test_loader)  # [n]
