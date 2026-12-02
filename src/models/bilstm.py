"""Approved bidirectional LSTM factory with lazy TensorFlow import."""


def build_bilstm(input_dim=20000,max_len=28,seed=42):
    import tensorflow as tf
    if input_dim<3 or max_len<1:
        raise ValueError('Invalid integer input contract')
    tf.keras.utils.set_random_seed(seed)
    model=tf.keras.Sequential([
        tf.keras.Input(shape=(max_len,),dtype='int32',name='token_ids'),
        tf.keras.layers.Embedding(input_dim,128,mask_zero=True,name='embedding'),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64,return_sequences=False,
                                    dropout=0,recurrent_dropout=0),name='bidirectional_lstm'),
        tf.keras.layers.Dropout(.3,seed=seed,name='recurrent_dropout'),
        tf.keras.layers.Dense(64,activation='relu',name='hidden'),
        tf.keras.layers.Dropout(.3,seed=seed,name='hidden_dropout'),
        tf.keras.layers.Dense(3,activation='softmax',name='sentiment'),
    ],name='bilstm_sentiment')
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),
                  loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    return model
