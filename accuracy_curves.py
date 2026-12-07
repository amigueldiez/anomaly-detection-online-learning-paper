"""Store and aggregate flow-by-flow cumulative test accuracy."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def cumulative_accuracy(labels, predictions):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if labels.ndim != 1 or labels.shape != predictions.shape:
        raise ValueError('Expected a prediction for each label in stream order')
    return np.cumsum(labels == predictions) / np.arange(1, len(labels) + 1)


def save_curve(path, values):
    """Write a NumPy sidecar without leaving a partial file on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            np.save(temporary, np.asarray(values, dtype=float), allow_pickle=False)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def save_test_curve(output_json, payload, values):
    path = Path(output_json).with_suffix('.accuracy.npy')
    save_curve(path, values)
    payload['test_accuracy_curve'] = path.name
    print(f'Cumulative test accuracy saved to {path}')


def has_test_curve(raw_path, payload):
    name = payload.get('test_accuracy_curve')
    return bool(name and raw_path.with_name(name).is_file())


def aggregate_curves(raw_paths):
    """Return pointwise mean and sample SD, aligned by flow index."""
    count = 0
    for raw_path in raw_paths:
        with raw_path.open() as stream:
            result = json.load(stream)
        if not has_test_curve(raw_path, result):
            raise ValueError(f'{raw_path}: missing curve; rerun with --save-accuracy-curves')
        curve = np.load(raw_path.with_name(result['test_accuracy_curve']), allow_pickle=False)
        test = result['test']
        size = sum(test[key] for key in ('tp', 'tn', 'fp', 'fn'))
        if (curve.ndim != 1 or curve.size == 0 or curve.size != size
                or not np.all(np.isfinite(curve) & (curve >= 0) & (curve <= 1))
                or not np.isclose(curve[-1], test['accuracy'], rtol=0, atol=1e-12)):
            raise ValueError(f'{raw_path}: curve does not match the test metrics')
        if count == 0:
            mean = np.zeros_like(curve, dtype=float)
            sum_squares = np.zeros_like(mean)
        elif curve.shape != mean.shape:
            raise ValueError(f'{raw_path}: test stream length differs between seeds')
        count += 1
        # Welford's update avoids holding all runs in memory.
        delta = curve - mean
        mean += delta / count
        sum_squares += delta * (curve - mean)
    if count == 0:
        raise ValueError('At least one execution is required')
    return mean, np.sqrt(np.maximum(sum_squares, 0) / max(count - 1, 1))
