import numpy as np

SCALING = ("efficientnet", "densenet", "custom")


def class_weights(labels: np.ndarray) -> dict[int, float]:
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    total = counts.sum()
    return {int(c): float(total / (2 * counts[c])) for c in range(2) if counts[c] > 0}


def pixel_stats(images: np.ndarray) -> tuple[float, float]:
    values = images.astype(np.float64) / 255.0
    return float(values.mean()), float(values.std())


def augmentation(seed: int = 42):
    import keras

    return keras.Sequential(
        [
            keras.layers.RandomRotation(10 / 360, fill_mode="constant", seed=seed),
            keras.layers.RandomTranslation(0.05, 0.05, fill_mode="constant", seed=seed),
            keras.layers.RandomZoom(0.1, fill_mode="constant", seed=seed),
            keras.layers.RandomContrast(0.1, seed=seed),
        ],
        name="augmentation",
    )


def _scale(images, scaling: str, stats: tuple[float, float] | None):
    import tensorflow as tf

    x = tf.cast(images, tf.float32)
    if scaling == "custom":
        mean, std = stats if stats else (0.0, 1.0)
        return (x / 255.0 - mean) / std
    x = tf.image.grayscale_to_rgb(x)
    if scaling == "densenet":
        from keras.applications import densenet

        return densenet.preprocess_input(x)
    return x


def make_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    scaling: str,
    batch_size: int = 32,
    training: bool = False,
    augment: bool = False,
    stats: tuple[float, float] | None = None,
    seed: int = 42,
):
    import tensorflow as tf

    if scaling not in SCALING:
        raise ValueError(f"unknown scaling {scaling!r}; choose from {SCALING}")
    dataset = tf.data.Dataset.from_tensor_slices((images[..., None], labels.astype(np.float32)))
    if training:
        dataset = dataset.shuffle(len(labels), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.batch(batch_size)
    if training and augment:
        policy = augmentation(seed)
        dataset = dataset.map(
            lambda x, y: (policy(tf.cast(x, tf.float32), training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    dataset = dataset.map(lambda x, y: (_scale(x, scaling, stats), y), num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.prefetch(tf.data.AUTOTUNE)


def input_shape(scaling: str, size: int) -> tuple[int, int, int]:
    return (size, size, 1 if scaling == "custom" else 3)
