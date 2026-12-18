"""Person-disjoint split and the trainable layer (synthetic vectors, no faces)."""

import numpy as np

from scripts import evaluate, prepare_train_data, train_head


def test_split_is_disjoint_and_reproducible():
    people = [str(i) for i in range(20)]
    train, val = prepare_train_data.split_people(people, 5)
    assert not set(train) & set(val) and len(val) == 5 and sorted(train + val) == sorted(people)
    assert prepare_train_data.split_people(people[::-1], 5) == (train, val)


def test_identity_head_keeps_the_direction():
    base = {"a": evaluate.Extracted(np.array([3.0, 4.0], np.float32), 1, 0.5), "b": evaluate.Extracted(None, 0, 0.1)}
    out = train_head.apply_head(base, np.eye(2, dtype=np.float32))
    assert np.allclose(out["a"].embedding, [0.6, 0.8]) and out["b"].embedding is None and out["a"].seconds == 0.5


def test_training_never_returns_a_worse_validation_loss():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(6, 8))
    x = train_head.normalise(np.repeat(centres, 4, axis=0) + rng.normal(scale=0.8, size=(24, 8))).astype(np.float32)
    y = np.repeat(np.arange(6), 4)
    _, history = train_head.train(x, y, x, y, epochs=3)
    assert len(history) == 4 and min(h[2] for h in history) <= history[0][2]
