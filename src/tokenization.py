"""Train-only Keras vocabulary and label encoder; no transformer downloads."""

import hashlib
import json
import math
import pickle
from .contracts import LABELS, canonical_digest


def trusted_load(path, expected_sha256):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError('Trusted project artifact hash mismatch')
    return pickle.loads(payload)


def fit_encoding(rows, assignments, spec_hash, resource_hash):
    import numpy as np
    from sklearn.preprocessing import LabelEncoder
    from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json
    train_ids = {r['sample_id'] for r in assignments if r['partition'] == 'train'}
    train = sorted((r for r in rows if r['sample_id'] in train_ids), key=lambda r:r['sample_id'])
    if len(train) != len(train_ids) or not train:
        raise ValueError('Training ID coverage failed')
    encoder = LabelEncoder().fit([r['simple_label'] for r in train])
    if list(encoder.classes_) != list(LABELS) or encoder.transform(list(LABELS)).tolist() != [0,1,2]:
        raise ValueError('Label order mismatch')
    unique = {t for r in train for t in r['recurrent_text'].split()}
    cap = min(20000, len(unique) + 2)
    tokenizer = Tokenizer(num_words=cap, oov_token='<OOV>', lower=False, filters='', split=' ')
    tokenizer.fit_on_texts([r['recurrent_text'] for r in train])
    # Keras word_docs uses set iteration, which changes pickle insertion order.
    # Canonicalize nested JSON mappings without changing learned token indices.
    state = json.loads(tokenizer.to_json())
    for key in ('word_counts', 'word_docs', 'index_docs', 'word_index', 'index_word'):
        state['config'][key] = json.dumps(json.loads(state['config'][key]), sort_keys=True)
    tokenizer = tokenizer_from_json(json.dumps(state, sort_keys=True))
    lengths = [len(r['recurrent_text'].split()) for r in train]
    percentile = float(np.percentile(lengths, 95, method='linear'))
    config = dict(schema_version=1, training_ID_hash=canonical_digest(sorted(train_ids)), num_words=cap, input_dim=cap,
                  training_unique_tokens=len(unique), training_length_p95=percentile, percentile_method='linear',
                  max_len=max(16,min(256,math.ceil(percentile))), padding='post', truncating='post', pad_index=0,
                  oov_token='<OOV>', oov_index=1, lower=False, filters='', split=' ', mask_zero=True,
                  preprocessing_sha256=spec_hash, resource_sha256=resource_hash, label_order=list(LABELS))
    assert tokenizer.word_index['<OOV>'] == 1
    return encoder, tokenizer, config


def encode_rows(rows, tokenizer, encoder, config):
    import numpy as np
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    sequences = tokenizer.texts_to_sequences([r['recurrent_text'] for r in rows])
    x = pad_sequences(sequences, maxlen=config['max_len'], padding='post', truncating='post', value=0)
    y = encoder.transform([r['simple_label'] for r in rows])
    if x.shape != (len(rows),config['max_len']) or len(y) != len(rows) or not np.all(x.any(axis=1)):
        raise ValueError('Sequence shape/empty/alignment failure')
    if x.min() < 0 or x.max() >= config['input_dim']:
        raise ValueError('Token outside embedding range')
    if y.tolist() != [r['label_id'] for r in rows]:
        raise ValueError('Label alignment failure')
    return x, y
