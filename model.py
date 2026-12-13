"""Shared CNN with two supervised output heads."""
from tensorflow import keras
from tensorflow.keras import layers

def build_model():
    inputs = keras.Input(shape=(32, 32, 3), dtype='uint8')
    x = layers.Rescaling(1./255)(inputs)
    x = layers.Conv2D(32, 3, activation='relu')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation='relu')(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    sign = layers.Dense(43, activation='softmax', name='sign')(x)
    occlusion = layers.Dense(1, activation='sigmoid', name='occlusion')(x)
    model = keras.Model(inputs, {'sign': sign, 'occlusion': occlusion})
    model.compile(optimizer='adam',
                  loss={'sign': 'sparse_categorical_crossentropy', 'occlusion': 'binary_crossentropy'},
                  loss_weights={'sign': 1., 'occlusion': 1.},
                  metrics={'sign': [keras.metrics.SparseCategoricalAccuracy(name='accuracy')],
                           'occlusion': [keras.metrics.BinaryAccuracy(name='accuracy')]})
    return model
