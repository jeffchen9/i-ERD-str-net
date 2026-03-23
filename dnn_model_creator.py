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

from tensorflow.keras.layers import Input, Flatten, Convolution2D, MaxPooling2D, concatenate, Activation, \
    BatchNormalization, Dense
import keras
import tensorflow as tf


def __relu(x):
    return Activation("relu")(x)


def __linear(x):
    return Activation("linear")(x)


def __tanh(x):
    return Activation("tanh")(x)


def create_model(lambda_1=0.001, lambda_2=0.0005) -> keras.Model:
    """
    Create the i-ERD-str-net model. The code is adapted from Kim, T., O.-S. Kwon, and J. Song (2019), Response
    Prediction of Nonlinear Hysteretic Systems by Deep Neural Networks, Neural Networks, Vol. 111, pp. 1–10. However,
    there is the addition of regularization for certain layers. Permission has been obtained from the authors.

    :param lambda_1: the first regularization parameter.
    :param lambda_2: the second regularization parameter.
    :return: the model.
    """
    # 0.001 from Kim, T., O. Kwon, and J. Song (2023), Deep Learning-Based Seismic Response Prediction of Hysteretic
    # Systems with Degradation and Pinching, Earthquake Engineering and Structural Dynamics, 52(8), pp. 2384–2406.
    l2 = tf.keras.regularizers.l2(lambda_1)
    # 0.0005 from Kim et al. (2023)
    l2_2 = tf.keras.regularizers.l2(lambda_2)

    hyst_input = Input(shape=(80, 2, 1))
    hyst_prev = hyst_input

    hyst1 = Convolution2D(32, (2, 2), padding="SAME")(hyst_prev)
    hyst2 = Convolution2D(16, (4, 2), padding="SAME")(hyst_prev)
    hyst3 = Convolution2D(8, (8, 2), padding="SAME")(hyst_prev)
    hyst4 = Convolution2D(4, (16, 2), padding="SAME")(hyst_prev)

    hyst_prev2 = concatenate([hyst_prev, hyst1, hyst2, hyst3, hyst4], 3)
    hyst_prev2 = __tanh(hyst_prev2)

    hyst1 = Convolution2D(32, (2, 2), padding="SAME")(hyst_prev2)
    hyst2 = Convolution2D(16, (4, 2), padding="SAME")(hyst_prev2)
    hyst3 = Convolution2D(8, (8, 2), padding="SAME")(hyst_prev2)
    hyst4 = Convolution2D(4, (16, 2), padding="SAME")(hyst_prev2)

    hyst_prev3 = concatenate([hyst_prev2, hyst1, hyst2, hyst3, hyst4], 3)
    hyst_prev3 = __relu(hyst_prev3)
    hyst_prev3 = BatchNormalization(axis=-1)(hyst_prev3)

    hyst1 = Convolution2D(4, (2, 2), padding="SAME")(hyst_prev3)
    hyst1 = MaxPooling2D(pool_size=(2, 1), padding="valid")(hyst1)
    hyst1 = __relu(hyst1)

    hyst1 = BatchNormalization(axis=-1)(hyst1)
    hyst1 = Convolution2D(8, (2, 2), padding="SAME")(hyst1)
    hyst1 = MaxPooling2D(pool_size=(2, 1), padding="valid")(hyst1)
    hyst1 = __relu(hyst1)

    hyst1 = BatchNormalization(axis=-1)(hyst1)
    hyst1 = Convolution2D(16, (2, 2), padding="SAME")(hyst1)
    hyst1 = MaxPooling2D(pool_size=(2, 1), padding="valid")(hyst1)
    hyst1 = __relu(hyst1)

    hyst2 = Convolution2D(4, (4, 2), padding="SAME")(hyst_prev3)
    hyst2 = MaxPooling2D(pool_size=(2, 1), padding="valid")(hyst2)
    hyst2 = __relu(hyst2)

    hyst2 = BatchNormalization(axis=-1)(hyst2)
    hyst2 = Convolution2D(8, (4, 2), padding="SAME")(hyst2)
    hyst2 = MaxPooling2D(pool_size=(2, 1), padding="valid")(hyst2)
    hyst2 = __relu(hyst2)

    hyst2 = BatchNormalization(axis=-1)(hyst2)
    hyst2 = Convolution2D(16, (4, 2), padding="SAME")(hyst2)
    hyst2 = MaxPooling2D(pool_size=(2, 1), padding="valid")(hyst2)
    hyst2 = __relu(hyst2)

    hyst3 = Convolution2D(4, (8, 2), padding="SAME")(hyst_prev3)
    hyst3 = MaxPooling2D(pool_size=(2, 1), padding="valid")(hyst3)
    hyst3 = __relu(hyst3)

    hyst3 = BatchNormalization(axis=-1)(hyst3)
    hyst3 = Convolution2D(8, (8, 2), padding="SAME")(hyst3)
    hyst3 = MaxPooling2D(pool_size=(2, 1), padding="valid")(hyst3)
    hyst3 = __relu(hyst3)

    hyst3 = BatchNormalization(axis=-1)(hyst3)
    hyst3 = Convolution2D(16, (8, 2), padding="SAME")(hyst3)
    hyst3 = MaxPooling2D(pool_size=(2, 1), padding="valid")(hyst3)
    hyst3 = __relu(hyst3)

    hyst4 = Convolution2D(4, (16, 2), padding="SAME")(hyst_prev3)
    hyst4 = MaxPooling2D(pool_size=(2, 1), padding="valid")(hyst4)
    hyst4 = __relu(hyst4)

    hyst4 = BatchNormalization(axis=-1)(hyst4)
    hyst4 = Convolution2D(8, (16, 2), padding="SAME")(hyst4)
    hyst4 = MaxPooling2D(pool_size=(2, 1), padding="valid")(hyst4)
    hyst4 = __relu(hyst4)

    hyst4 = BatchNormalization(axis=-1)(hyst4)
    hyst4 = Convolution2D(16, (16, 2), padding="SAME")(hyst4)
    hyst4 = MaxPooling2D(pool_size=(2, 1), padding="valid")(hyst4)
    hyst4 = __relu(hyst4)

    hyst1 = Flatten()(hyst1)
    hyst2 = Flatten()(hyst2)
    hyst3 = Flatten()(hyst3)
    hyst4 = Flatten()(hyst4)

    hyst1 = BatchNormalization(axis=-1)(hyst1)
    hyst1 = Dense(units=64)(hyst1)
    hyst1 = __relu(hyst1)

    hyst1 = BatchNormalization(axis=-1)(hyst1)
    hyst1 = Dense(units=16)(hyst1)
    hyst1 = __relu(hyst1)

    hyst2 = BatchNormalization(axis=-1)(hyst2)
    hyst2 = Dense(units=64)(hyst2)
    hyst2 = __relu(hyst2)

    hyst2 = BatchNormalization(axis=-1)(hyst2)
    hyst2 = Dense(units=16)(hyst2)
    hyst2 = __relu(hyst2)

    hyst3 = BatchNormalization(axis=-1)(hyst3)
    hyst3 = Dense(units=64)(hyst3)
    hyst3 = __relu(hyst3)

    hyst3 = BatchNormalization(axis=-1)(hyst3)
    hyst3 = Dense(units=16)(hyst3)
    hyst3 = __relu(hyst3)

    hyst4 = BatchNormalization(axis=-1)(hyst4)
    hyst4 = Dense(units=64)(hyst4)
    hyst4 = __relu(hyst4)

    hyst4 = BatchNormalization(axis=-1)(hyst4)
    hyst4 = Dense(units=16)(hyst4)
    hyst4 = __relu(hyst4)

    hyst_prev4 = concatenate([hyst1, hyst2, hyst3, hyst4])

    hyst = BatchNormalization(axis=-1)(hyst_prev4)
    hyst = Dense(units=48)(hyst)
    hyst = __relu(hyst)

    hyst = BatchNormalization(axis=-1)(hyst)
    hyst = Dense(units=64)(hyst)
    hyst = __relu(hyst)

    sa_input = Input(shape=(110,))
    gm_sa = sa_input

    gm_sa = BatchNormalization(axis=-1)(gm_sa)
    gm_sa = Dense(units=128)(gm_sa)
    gm_sa = __relu(gm_sa)

    gm_sa = BatchNormalization(axis=-1)(gm_sa)
    gm_sa = Dense(units=256)(gm_sa)
    gm_sa = __relu(gm_sa)

    gm_sa = BatchNormalization(axis=-1)(gm_sa)
    gm_sa = Dense(units=64)(gm_sa)
    gm_sa = __relu(gm_sa)

    merged2 = concatenate([hyst, gm_sa])
    merged2 = BatchNormalization(axis=-1)(merged2)

    gm_sa_sa = Dense(units=128, kernel_regularizer=l2)(merged2)
    gm_sa_sa = __relu(gm_sa_sa)

    gm_sa_sa = BatchNormalization(axis=-1)(gm_sa_sa)
    gm_sa_sa = Dense(units=64, kernel_regularizer=l2)(gm_sa_sa)
    gm_sa_sa = __relu(gm_sa_sa)

    gm_sa_sa = BatchNormalization(axis=-1)(gm_sa_sa)
    gm_sa_sa = Dense(units=32, kernel_regularizer=l2)(gm_sa_sa)
    gm_sa_sa = __relu(gm_sa_sa)

    gm_input = Input(shape=(7,))
    gm_mr = gm_input

    gm_mr = BatchNormalization(axis=-1)(gm_mr)
    gm_mr = Dense(units=16)(gm_mr)
    gm_mr = __relu(gm_mr)

    gm_mr = BatchNormalization(axis=-1)(gm_mr)
    gm_mr = Dense(units=32)(gm_mr)
    gm_mr = __relu(gm_mr)

    gm_mr = BatchNormalization(axis=-1)(gm_mr)
    gm_mr = Dense(units=16)(gm_mr)
    gm_mr = __relu(gm_mr)

    merged3 = concatenate([hyst, gm_mr])
    merged3 = BatchNormalization(axis=-1)(merged3)

    gm_mr_mr = Dense(units=128, kernel_regularizer=l2)(merged3)
    gm_mr_mr = __relu(gm_mr_mr)

    gm_mr_mr = BatchNormalization(axis=-1)(gm_mr_mr)
    gm_mr_mr = Dense(units=64, kernel_regularizer=l2)(gm_mr_mr)
    gm_mr_mr = __relu(gm_mr_mr)

    gm_mr_mr = BatchNormalization(axis=-1)(gm_mr_mr)
    gm_mr_mr = Dense(units=32, kernel_regularizer=l2)(gm_mr_mr)
    gm_mr_mr = __relu(gm_mr_mr)

    groundmotion_input = Input(shape=(3,))
    groundmotion = groundmotion_input

    groundmotion = BatchNormalization(axis=-1)(groundmotion)
    groundmotion = Dense(units=16)(groundmotion)
    groundmotion = __relu(groundmotion)

    groundmotion = BatchNormalization(axis=-1)(groundmotion)
    groundmotion = Dense(units=32)(groundmotion)
    groundmotion = __relu(groundmotion)

    groundmotion = BatchNormalization(axis=-1)(groundmotion)
    groundmotion = Dense(units=16)(groundmotion)
    groundmotion = __relu(groundmotion)

    merged4 = concatenate([hyst, groundmotion])
    merged4 = BatchNormalization(axis=-1)(merged4)

    gm_p_p = Dense(units=128, kernel_regularizer=l2)(merged4)
    gm_p_p = __relu(gm_p_p)

    gm_p_p = BatchNormalization(axis=-1)(gm_p_p)
    gm_p_p = Dense(units=64, kernel_regularizer=l2)(gm_p_p)
    gm_p_p = __relu(gm_p_p)

    gm_p_p = BatchNormalization(axis=-1)(gm_p_p)
    gm_p_p = Dense(units=32, kernel_regularizer=l2)(gm_p_p)
    gm_p_p = __relu(gm_p_p)

    merged = concatenate([hyst, gm_p_p, gm_sa_sa, gm_mr_mr])
    merged = BatchNormalization(axis=-1)(merged)

    regressor = Dense(units=256, kernel_regularizer=l2_2)(merged)
    regressor = __relu(regressor)

    regressor = BatchNormalization(axis=-1)(regressor)
    regressor = Dense(units=128, kernel_regularizer=l2_2)(regressor)
    regressor = __relu(regressor)

    regressor = BatchNormalization(axis=-1)(regressor)
    regressor = Dense(units=64, kernel_regularizer=l2_2)(regressor)
    regressor = __relu(regressor)

    regressor = BatchNormalization(axis=-1)(regressor)
    regressor = Dense(units=32, kernel_regularizer=l2_2)(regressor)
    regressor = __relu(regressor)

    regressor = BatchNormalization(axis=-1)(regressor)
    regressor = Dense(units=1, kernel_regularizer=l2_2)(regressor)
    regressor = __linear(regressor)

    model = tf.keras.Model(inputs=(hyst_input, groundmotion_input, gm_input, sa_input), outputs=regressor)
    model.compile(loss="mean_squared_error", optimizer="Adam")

    return model
