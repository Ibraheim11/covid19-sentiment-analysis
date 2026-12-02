"""Framework-independent recurrent selection, metrics and complete batch coverage."""

from dataclasses import asdict, dataclass
import numpy as np


def validate_probabilities(probabilities):
    p = np.asarray(probabilities)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('Expected finite fixed-order three-class probabilities')
    if not np.allclose(p.sum(axis=1), 1, atol=1e-5, rtol=1e-4):
        raise ValueError('Probabilities are not normalized')
    return p


def validation_metrics(labels, probabilities):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    p = validate_probabilities(probabilities)
    y = np.asarray(labels)
    if y.shape != (len(p),) or not np.isin(y, [0, 1, 2]).all() or not len(y):
        raise ValueError('Invalid validation labels or alignment')
    prediction = p.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(y, prediction, labels=[0,1,2], zero_division=0)
    return dict(loss=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-7, 1)).mean()),
                accuracy=float(accuracy_score(y, prediction)), macro_precision=float(precision.mean()),
                macro_recall=float(recall.mean()), macro_f1=float(f1.mean()),
                weighted_f1=float(np.average(f1, weights=support)),
                per_class=[dict(label_id=i, precision=float(precision[i]), recall=float(recall[i]),
                                f1=float(f1[i]), support=int(support[i])) for i in range(3)],
                confusion_matrix=confusion_matrix(y, prediction, labels=[0,1,2]).tolist())


def batch_indices(size, batch_size, epoch, seed=42):
    if size < 1 or batch_size not in (32,64) or epoch < 1:
        raise ValueError('Invalid recurrent batch contract')
    order = np.random.default_rng(seed + epoch).permutation(size)
    return [order[start:start+batch_size] for start in range(0, size, batch_size)]


@dataclass
class SelectionState:
    completed_epochs: int = 0
    selected_epoch: int | None = None
    best_score: float | None = None
    wait: int = 0
    minimum_epochs: int = 5
    maximum_epochs: int = 10
    patience: int = 2

    def observe(self, epoch, macro_f1):
        if epoch != self.completed_epochs + 1 or not np.isfinite(macro_f1) or not 0 <= macro_f1 <= 1:
            raise ValueError('Nonsequential epoch or invalid selection metric')
        improved = self.best_score is None or macro_f1 > self.best_score
        if improved:
            self.best_score, self.selected_epoch, self.wait = float(macro_f1), epoch, 0
        else:
            self.wait += 1
        self.completed_epochs = epoch
        stop = epoch >= self.maximum_epochs or (epoch >= self.minimum_epochs and self.wait >= self.patience)
        return improved, stop

    def to_dict(self):
        return asdict(self)
