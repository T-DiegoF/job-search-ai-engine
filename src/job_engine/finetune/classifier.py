"""Pure-Python TF-IDF multinomial logistic regression with int8 weight export."""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from job_engine.domain.models import JobPosting
from job_engine.finetune.labels import posting_document
from job_engine.finetune.models import (
    CLASSIFIER_MODEL_ID,
    LABEL_REVIEW,
    TRIAGE_LABELS,
    ClassificationResult,
    CompactRecord,
    QuantizationReport,
    TriageLabel,
)
from job_engine.finetune.paths import (
    ARTIFACT_FILENAME,
    INT8_ARTIFACT_FILENAME,
    confined_artifact,
    resolve_output_dir,
)

_TOKEN_RE = re.compile(r"[a-z0-9+#.]{2,}")
_MAX_VOCAB = 1200
_MIN_DF = 1
_EPOCHS = 90
_LEARNING_RATE = 0.35
_L2 = 0.012
_ESCALATE_CONFIDENCE = 0.62
_TEMPERATURE_GRID = (0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5)
_INT8_MAX = 127


class JobTriageClassifier:
    """Trainable distilled classifier used for high-volume first-pass triage."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []
        self.weights: list[list[float]] = []
        self.bias: list[float] = []
        self.temperature = 1.0
        self.quantized = False
        self.int8_weights: list[list[int]] = []
        self.int8_bias: list[int] = []
        self.weight_scale = 1.0
        self.bias_scale = 1.0
        self.trained = False

    def fit(
        self,
        records: list[CompactRecord],
        *,
        val_records: list[CompactRecord] | None = None,
    ) -> None:
        """Train TF-IDF features and a regularized softmax classifier."""
        if not records:
            raise ValueError("training records must not be empty")
        documents = [_tokenize(row.text) for row in records]
        self.vocab, self.idf = _build_vocab(documents)
        features = [_tfidf(tokens, self.vocab, self.idf) for tokens in documents]
        labels = [_label_index(row.label) for row in records]
        n_features = len(self.vocab)
        n_classes = len(TRIAGE_LABELS)
        self.weights = [[0.0] * n_features for _ in range(n_classes)]
        self.bias = [0.0] * n_classes
        for _ in range(_EPOCHS):
            _sgd_epoch(self.weights, self.bias, features, labels)
        self.temperature = _calibrate_temperature(
            self.weights,
            self.bias,
            val_records or records,
            self.vocab,
            self.idf,
        )
        self.quantized = False
        self.trained = True
        self._refresh_int8()

    def classify_text(self, text: str, *, quantized: bool | None = None) -> ClassificationResult:
        """Classify free text and recommend escalation for review or low confidence."""
        self._require_trained()
        use_quantized = self.quantized if quantized is None else quantized
        vector = _tfidf(_tokenize(text), self.vocab, self.idf)
        logits = self._logits(vector, quantized=use_quantized)
        probabilities = _softmax([value / self.temperature for value in logits])
        best_index = max(range(len(probabilities)), key=lambda idx: probabilities[idx])
        label = TRIAGE_LABELS[best_index]
        confidence = probabilities[best_index]
        escalate, reason = _escalation(label, confidence)
        return ClassificationResult(
            label=label,
            confidence=confidence,
            probabilities={
                TRIAGE_LABELS[idx]: probabilities[idx] for idx in range(len(TRIAGE_LABELS))
            },
            escalate=escalate,
            escalation_reason=reason,
            quantized=use_quantized,
            model_id=CLASSIFIER_MODEL_ID,
        )

    def classify_posting(
        self,
        job: JobPosting,
        *,
        quantized: bool | None = None,
    ) -> ClassificationResult:
        """Classify a normalized job posting."""
        return self.classify_text(posting_document(job), quantized=quantized)

    def enable_int8(self) -> None:
        """Switch inference to the int8-quantized weight copy."""
        self._require_trained()
        self._refresh_int8()
        self.quantized = True

    def save(
        self,
        output_dir: Path | str,
        *,
        quantized: bool = False,
        base_dir: Path | str | None = None,
    ) -> Path:
        """Write a confined JSON artifact and return its path."""
        self._require_trained()
        directory = resolve_output_dir(output_dir, base_dir=base_dir)
        directory.mkdir(parents=True, exist_ok=True)
        filename = INT8_ARTIFACT_FILENAME if quantized else ARTIFACT_FILENAME
        path = confined_artifact(directory, filename)
        payload = self._artifact_payload(quantized=quantized)
        path.write_text(json.dumps(payload, ensure_ascii=True) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str) -> JobTriageClassifier:
        """Load a previously saved float32 or int8 artifact."""
        artifact = Path(path).expanduser().resolve()
        if not artifact.is_file():
            raise FileNotFoundError(f"classifier artifact not found: {artifact}")
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        model = cls()
        model.vocab = {str(key): int(value) for key, value in payload["vocab"].items()}
        model.idf = [float(value) for value in payload["idf"]]
        model.temperature = float(payload["temperature"])
        model.quantized = bool(payload.get("quantized", False))
        if model.quantized:
            model.int8_weights = [[int(value) for value in row] for row in payload["int8_weights"]]
            model.int8_bias = [int(value) for value in payload["int8_bias"]]
            model.weight_scale = float(payload["weight_scale"])
            model.bias_scale = float(payload["bias_scale"])
            model.weights = _dequantize_matrix(model.int8_weights, model.weight_scale)
            model.bias = _dequantize_vector(model.int8_bias, model.bias_scale)
        else:
            model.weights = [[float(value) for value in row] for row in payload["weights"]]
            model.bias = [float(value) for value in payload["bias"]]
            model._refresh_int8()
        model.trained = True
        return model

    def artifact_size_kb(self, *, quantized: bool) -> float:
        """Return the serialized artifact size in kilobytes."""
        payload = json.dumps(self._artifact_payload(quantized=quantized), ensure_ascii=True)
        return len(payload.encode("utf-8")) / 1024.0

    def quantization_report(self, records: list[CompactRecord]) -> QuantizationReport:
        """Compare float32 and int8 accuracy, macro-F1, and artifact size."""
        float_preds = [self.classify_text(row.text, quantized=False).label for row in records]
        int8_preds = [self.classify_text(row.text, quantized=True).label for row in records]
        gold = [row.label for row in records]
        float_acc = _accuracy(gold, float_preds)
        int8_acc = _accuracy(gold, int8_preds)
        agreement = _accuracy(float_preds, int8_preds)
        float_size = self.artifact_size_kb(quantized=False)
        int8_size = self.artifact_size_kb(quantized=True)
        reduction = 0.0 if math.isclose(float_size, 0.0) else 1.0 - (int8_size / float_size)
        return QuantizationReport(
            float32_accuracy=float_acc,
            int8_accuracy=int8_acc,
            float32_macro_f1=_macro_f1(gold, float_preds),
            int8_macro_f1=_macro_f1(gold, int8_preds),
            float32_size_kb=float_size,
            int8_size_kb=int8_size,
            size_reduction_ratio=reduction,
            prediction_agreement=agreement,
        )

    def _logits(self, vector: dict[int, float], *, quantized: bool) -> list[float]:
        weights = (
            _dequantize_matrix(self.int8_weights, self.weight_scale) if quantized else self.weights
        )
        bias = _dequantize_vector(self.int8_bias, self.bias_scale) if quantized else self.bias
        logits: list[float] = []
        for class_index, class_weights in enumerate(weights):
            score = bias[class_index]
            for feature_index, value in vector.items():
                score += class_weights[feature_index] * value
            logits.append(score)
        return logits

    def _refresh_int8(self) -> None:
        self.int8_weights, self.weight_scale = _quantize_matrix(self.weights)
        self.int8_bias, self.bias_scale = _quantize_vector(self.bias)

    def _artifact_payload(self, *, quantized: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "model_id": CLASSIFIER_MODEL_ID,
            "labels": list(TRIAGE_LABELS),
            "vocab": self.vocab,
            "idf": self.idf,
            "temperature": self.temperature,
            "quantized": quantized,
        }
        if quantized:
            payload["int8_weights"] = self.int8_weights
            payload["int8_bias"] = self.int8_bias
            payload["weight_scale"] = self.weight_scale
            payload["bias_scale"] = self.bias_scale
        else:
            payload["weights"] = self.weights
            payload["bias"] = self.bias
        return payload

    def _require_trained(self) -> None:
        if not self.trained:
            raise RuntimeError("classifier has not been trained")


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    grams = list(tokens)
    grams.extend(f"{left}_{right}" for left, right in itertools.pairwise(tokens))
    return grams


def _build_vocab(documents: list[list[str]]) -> tuple[dict[str, int], list[float]]:
    df: Counter[str] = Counter()
    for tokens in documents:
        df.update(set(tokens))
    ranked = [
        token
        for token, count in sorted(df.items(), key=lambda item: (-item[1], item[0]))
        if count >= _MIN_DF
    ][:_MAX_VOCAB]
    vocab = {token: index for index, token in enumerate(ranked)}
    n_docs = max(1, len(documents))
    idf = [math.log((1.0 + n_docs) / (1.0 + df[token])) + 1.0 for token in ranked]
    return vocab, idf


def _tfidf(tokens: list[str], vocab: dict[str, int], idf: list[float]) -> dict[int, float]:
    counts = Counter(token for token in tokens if token in vocab)
    if not counts:
        return {}
    max_tf = max(counts.values())
    vector: dict[int, float] = {}
    norm = 0.0
    for token, count in counts.items():
        index = vocab[token]
        value = (count / max_tf) * idf[index]
        vector[index] = value
        norm += value * value
    scale = math.sqrt(norm) if norm > 0 else 1.0
    return {index: value / scale for index, value in vector.items()}


def _sgd_epoch(
    weights: list[list[float]],
    bias: list[float],
    features: list[dict[int, float]],
    labels: list[int],
) -> None:
    n_classes = len(weights)
    for vector, label in zip(features, labels, strict=True):
        logits = []
        for class_index in range(n_classes):
            score = bias[class_index]
            class_weights = weights[class_index]
            for feature_index, value in vector.items():
                score += class_weights[feature_index] * value
            logits.append(score)
        probs = _softmax(logits)
        for class_index in range(n_classes):
            error = probs[class_index] - (1.0 if class_index == label else 0.0)
            bias[class_index] -= _LEARNING_RATE * error
            class_weights = weights[class_index]
            for feature_index, value in vector.items():
                gradient = error * value + _L2 * class_weights[feature_index]
                class_weights[feature_index] -= _LEARNING_RATE * gradient


def _calibrate_temperature(
    weights: list[list[float]],
    bias: list[float],
    records: list[CompactRecord],
    vocab: dict[str, int],
    idf: list[float],
) -> float:
    best_t = 1.0
    best_nll = float("inf")
    cached: list[tuple[list[float], int]] = []
    for row in records:
        vector = _tfidf(_tokenize(row.text), vocab, idf)
        logits = []
        for class_index, class_weights in enumerate(weights):
            score = bias[class_index]
            for feature_index, value in vector.items():
                score += class_weights[feature_index] * value
            logits.append(score)
        cached.append((logits, _label_index(row.label)))
    for temperature in _TEMPERATURE_GRID:
        nll = 0.0
        for logits, label in cached:
            probs = _softmax([value / temperature for value in logits])
            nll -= math.log(max(probs[label], 1e-12))
        if nll < best_nll:
            best_nll = nll
            best_t = temperature
    return best_t


def _softmax(logits: list[float]) -> list[float]:
    peak = max(logits)
    exps = [math.exp(value - peak) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


def _label_index(label: TriageLabel) -> int:
    return TRIAGE_LABELS.index(label)


def _escalation(label: TriageLabel, confidence: float) -> tuple[bool, str | None]:
    if label == LABEL_REVIEW:
        return True, "review_requires_frontier_prompt"
    if confidence < _ESCALATE_CONFIDENCE:
        return True, "low_confidence"
    return False, None


def _quantize_matrix(weights: list[list[float]]) -> tuple[list[list[int]], float]:
    scale = _scale_from_values([value for row in weights for value in row])
    quantized = [[_quantize_value(value, scale) for value in row] for row in weights]
    return quantized, scale


def _quantize_vector(values: list[float]) -> tuple[list[int], float]:
    scale = _scale_from_values(values)
    return [_quantize_value(value, scale) for value in values], scale


def _scale_from_values(values: list[float]) -> float:
    peak = max((abs(value) for value in values), default=0.0)
    if math.isclose(peak, 0.0):
        return 1.0
    return peak / float(_INT8_MAX)


def _quantize_value(value: float, scale: float) -> int:
    raw = round(value / scale)
    return max(-_INT8_MAX, min(_INT8_MAX, raw))


def _dequantize_matrix(weights: list[list[int]], scale: float) -> list[list[float]]:
    return [[value * scale for value in row] for row in weights]


def _dequantize_vector(values: list[int], scale: float) -> list[float]:
    return [value * scale for value in values]


def _accuracy(gold: Sequence[str], predicted: Sequence[str]) -> float:
    if not gold:
        return 0.0
    hits = sum(1 for left, right in zip(gold, predicted, strict=True) if left == right)
    return hits / len(gold)


def _macro_f1(gold: Sequence[str], predicted: Sequence[str]) -> float:
    scores: list[float] = []
    for label in TRIAGE_LABELS:
        precision, recall = _precision_recall(gold, predicted, label)
        if math.isclose(precision + recall, 0.0):
            scores.append(0.0)
        else:
            scores.append(2.0 * precision * recall / (precision + recall))
    return sum(scores) / len(scores)


def _precision_recall(
    gold: Sequence[str],
    predicted: Sequence[str],
    label: str,
) -> tuple[float, float]:
    true_positive = sum(
        1 for left, right in zip(gold, predicted, strict=True) if left == label and right == label
    )
    predicted_positive = sum(1 for item in predicted if item == label)
    actual_positive = sum(1 for item in gold if item == label)
    precision = 0.0 if predicted_positive == 0 else true_positive / predicted_positive
    recall = 0.0 if actual_positive == 0 else true_positive / actual_positive
    return precision, recall
