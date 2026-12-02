"""Simple RNN baseline factory; TensorFlow remains a lazy import."""


def build_simple_rnn(input_dim=20000, max_len=28, seed=42):
    import tensorflow as tf
    if input_dim < 3 or max_len < 1:
        raise ValueError('Invalid integer input contract')
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(max_len,), dtype='int32', name='token_ids'),
        tf.keras.layers.Embedding(input_dim, 128, mask_zero=True, name='embedding'),
        tf.keras.layers.SimpleRNN(64, name='simple_rnn'),
        tf.keras.layers.Dense(64, activation='relu', name='hidden'),
        tf.keras.layers.Dropout(.3, seed=seed, name='dropout'),
        tf.keras.layers.Dense(3, activation='softmax', name='sentiment'),
    ], name='simple_rnn_baseline')
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model
