"""Train one linear layer on top of the frozen Facenet512 embeddings, then compare before/after.

The layer starts as the identity matrix (exactly the current system). It learns with a batch-hard
triplet loss on data/train/ only; the epoch with the lowest VALIDATION loss is kept. The test set
(data/eval_ft/) is only used for the final comparison, written to reports_ft/{before,after}/.
The web application is not changed.

Run scripts/prepare_train_data.py first, then: python scripts/train_head.py
A variant with other settings: python scripts/train_head.py --lr 1e-3 --keep-close 0.001 --out reports_ft_v2
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from scripts import evaluate  # noqa: E402

MODEL, DETECTOR = "Facenet512", "opencv"
MARGIN, KEEP_CLOSE, LEARNING_RATE = 0.2, 0.01, 1e-4
EPOCHS, PEOPLE_PER_BATCH, PHOTOS_PER_PERSON = 40, 32, 4
SEED = 42


def normalise(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def batches(labels: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Index batches of PEOPLE_PER_BATCH people with PHOTOS_PER_PERSON photos each."""
    people = rng.permutation(np.unique(labels))
    out = []
    for start in range(0, len(people), PEOPLE_PER_BATCH):
        group = people[start:start + PEOPLE_PER_BATCH]
        if len(group) < 2:
            continue
        index = [rng.choice(np.flatnonzero(labels == p), PHOTOS_PER_PERSON,
                            replace=(labels == p).sum() < PHOTOS_PER_PERSON) for p in group]
        out.append(np.concatenate(index))
    return out


def triplet_loss(x, labels, weights):
    """Batch-hard: the farthest photo of the same person must be closer than the nearest other person."""
    import tensorflow as tf

    z = tf.math.l2_normalize(tf.matmul(x, weights), axis=1)
    distance = 1.0 - tf.matmul(z, z, transpose_b=True)
    same = tf.equal(labels[:, None], labels[None, :])
    farthest_same = tf.reduce_max(tf.where(same, distance, 0.0), axis=1)
    nearest_other = tf.reduce_min(tf.where(same, 4.0, distance), axis=1)
    return tf.reduce_mean(tf.nn.relu(farthest_same - nearest_other + MARGIN))


def train(x_train, y_train, x_val, y_val, epochs=EPOCHS, learning_rate=LEARNING_RATE, keep_close=KEEP_CLOSE):
    """Returns (best weights, history [(epoch, train_loss, val_loss)])."""
    import tensorflow as tf

    tf.random.set_seed(SEED)
    rng = np.random.default_rng(SEED)
    identity = tf.eye(x_train.shape[1])
    weights = tf.Variable(identity)
    optimizer = tf.keras.optimizers.Adam(learning_rate)
    val_batches = batches(y_val, np.random.default_rng(SEED))  # fixed, so epochs are comparable

    def mean_loss(x, y, groups):
        return float(np.mean([triplet_loss(x[i], y[i], weights) for i in groups]))

    history = [(0, mean_loss(x_train, y_train, batches(y_train, np.random.default_rng(SEED))),
                mean_loss(x_val, y_val, val_batches))]
    best, best_val = weights.numpy(), history[0][2]
    for epoch in range(1, epochs + 1):
        losses = []
        for index in batches(y_train, rng):
            with tf.GradientTape() as tape:
                loss = triplet_loss(x_train[index], y_train[index], weights)
                total = loss + keep_close * tf.reduce_sum(tf.square(weights - identity))
            optimizer.apply_gradients([(tape.gradient(total, weights), weights)])
            losses.append(float(loss))
        history.append((epoch, float(np.mean(losses)), mean_loss(x_val, y_val, val_batches)))
        print(f"epoch {epoch:2d}  train {history[-1][1]:.4f}  val {history[-1][2]:.4f}", flush=True)
        if history[-1][2] < best_val:
            best, best_val = weights.numpy(), history[-1][2]
    return best, history


def load_part(part: str, names: dict) -> tuple[np.ndarray, np.ndarray]:
    photos = []
    for path in sorted((ROOT / "data" / "train" / part).glob("*/*.jpg")):
        photos.append(evaluate.Photo(path, "unknown", path.parent.name,
                                     evaluate.hashlib.sha256(path.read_bytes()).hexdigest()))
    entries, _ = evaluate.extract_all(photos, MODEL, DETECTOR,
                                      ROOT / "reports" / "cache" / f"train_{part}_{MODEL}_{DETECTOR}.npz")
    kept = [(entries[p.cache_key].embedding, p.label) for p in photos if entries[p.cache_key].embedding is not None]
    for _, label in kept:
        names.setdefault(label, len(names))
    print(f"{part}: {len(kept)} foto berwajah dari {len(photos)}, {len({l for _, l in kept})} orang")
    x = normalise(np.array([e for e, _ in kept], dtype=np.float32))
    return x, np.array([names[label] for _, label in kept])


def plot_history(history, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs, train_loss, val_loss = zip(*history)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    ax.plot(epochs, train_loss, color=evaluate.FAR_COLOR, linewidth=2, label="Training loss")
    ax.plot(epochs, val_loss, color=evaluate.FRR_COLOR, linewidth=2, linestyle="--", label="Validation loss")
    ax.axvline(int(np.argmin(val_loss)), color="#5F6B7A", linewidth=1, linestyle=":")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Triplet loss")
    ax.set_title("Lapisan tambahan di atas Facenet512", fontsize=10, loc="left")
    ax.grid(color="#E3E6EA", linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def apply_head(entries: dict, weights: np.ndarray) -> dict:
    out = {}
    for key, e in entries.items():
        emb = None if e.embedding is None else (normalise(e.embedding[None, :]) @ weights)[0].astype(np.float32)
        out[key] = evaluate.Extracted(emb, e.n_faces, e.seconds)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--keep-close", type=float, default=KEEP_CLOSE)
    parser.add_argument("--out", default="reports_ft", help="output folder, relative to the project root")
    args = parser.parse_args()
    settings = evaluate.get_settings()
    out = ROOT / args.out
    print(f"learning rate {args.lr}, keep_close {args.keep_close}, keluaran {args.out}/")
    names: dict = {}
    x_train, y_train = load_part("train", names)
    x_val, y_val = load_part("val", names)
    weights, history = train(x_train, y_train, x_val, y_val, learning_rate=args.lr,
                             keep_close=args.keep_close)
    out.mkdir(exist_ok=True)
    np.savez(out / "head.npz", weights=weights)
    evaluate.pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss"]).to_csv(out / "loss.csv", index=False)
    plot_history(history, out / "loss.png")
    print(f"Epoch terbaik (val loss terendah): {min(history, key=lambda h: h[2])[0]}")

    cache_name = f"{MODEL}_{DETECTOR}.npz"
    base = evaluate.load_cache(ROOT / "reports" / "cache" / cache_name)
    for name, entries in (("before", base), ("after", apply_head(base, weights))):
        evaluate.save_cache(out / name / "cache" / cache_name, entries)
        print(f"===== {name} =====")
        evaluate.run(MODEL, DETECTOR, ["min", "top3"], ROOT / "data" / "eval_ft", settings.faces_dir,
                     out / name, settings.db_path)


if __name__ == "__main__":
    main()
