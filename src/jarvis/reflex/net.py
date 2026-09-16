"""The three-layer reflex network.

A deliberately small feedforward net: 48 inputs, two hidden layers, one
logit per tool. It exists to answer one question fast - *which tool is about
to be wanted* - so that a socket can be opened, a process warmed, or a prompt
prefix pre-encoded while the user is still speaking.

**It cannot authorise anything.** There is no execute path here, no handle on
the action engine, and no threshold above which something runs unattended.
The same rule `predict/predictor.py` states for the statistical predictor
applies with more force to a net, because a net's confidence is less legible:
a prediction is a reason to *prepare*, never a reason to *act*.

**Untrained means silent.** A freshly constructed net has random weights and
will still produce a confident-looking softmax over garbage. `ReflexModel`
tracks whether it has been fitted and returns nothing until it has, because
"I have no idea" is the correct output of an untrained model and a plausible
tool id is the dangerous one.

torch is imported lazily. Importing `jarvis.reflex` on a machine without it
should cost an honest error at the point of use, not a failure to start.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

from ..fastpath.intents import Intent
from .vector import LABELS, VECTOR_SIZE, ReflexState

logger = logging.getLogger("jarvis.reflex")

#: Hidden widths. Small on purpose - the whole point is a forward pass that
#: costs less than the decision it is racing.
HIDDEN = (128, 64)

#: Below this probability the net has not seen enough to be worth acting on,
#: and `predict` returns None rather than a weak guess. Warming the wrong
#: subsystem is cheap but not free, and a stream of low-confidence warms is
#: indistinguishable from warming everything.
MIN_PROBABILITY = 0.55


class TorchMissing(RuntimeError):
    """torch is not installed. The reflex net cannot run without it."""


def _torch() -> Any:
    try:
        import torch  # noqa: PLC0415 - lazy on purpose
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise TorchMissing(
            "the reflex net needs torch; install it or use the statistical "
            "predictor in jarvis.predict instead"
        ) from exc
    return torch


@dataclass(frozen=True)
class Prediction:
    """One guess about what to prepare for."""

    label: Intent
    probability: float
    #: Every label with its probability, highest first. Kept so a caller can
    #: warm the top two when they are close, and so a log shows the shape of
    #: the decision rather than only its winner.
    ranked: Tuple[Tuple[Intent, float], ...] = ()

    @property
    def confident(self) -> bool:
        return self.probability >= MIN_PROBABILITY

    def describe(self) -> str:
        top = ", ".join(f"{i.value}={p:.2f}" for i, p in self.ranked[:3])
        return f"{self.label.value} ({self.probability:.2f}) [{top}]"


def build_network(input_size: int = VECTOR_SIZE, outputs: int = len(LABELS)) -> Any:
    """The 3-layer stack. Separate from the model so it can be inspected."""
    torch = _torch()
    from torch import nn  # noqa: PLC0415

    return nn.Sequential(
        nn.Linear(input_size, HIDDEN[0]),
        nn.ReLU(),
        nn.Linear(HIDDEN[0], HIDDEN[1]),
        nn.ReLU(),
        nn.Linear(HIDDEN[1], outputs),
    )


class ReflexModel:
    """Train, save, and run the reflex net.

    Logits in, softmax out, no gradient at inference. `fitted` gates every
    prediction; see the module docstring for why an untrained net must stay
    quiet rather than guess.
    """

    def __init__(
        self,
        vocabulary: Sequence[str] = (),
        labels: Sequence[Intent] = LABELS,
        seed: Optional[int] = None,
    ) -> None:
        self.vocabulary = tuple(vocabulary)
        self.labels = tuple(labels)
        self.fitted = False
        self._torch = _torch()
        if seed is not None:
            self._torch.manual_seed(int(seed))
        self.network = build_network(VECTOR_SIZE, len(self.labels))
        self.network.eval()

    # ---- inference ----------------------------------------------------------

    def predict(self, state: ReflexState) -> Optional[Prediction]:
        """What to prepare for, or None when the net has nothing to say."""
        if not self.fitted:
            return None

        torch = self._torch
        features = torch.tensor(
            [state.to_vector(self.vocabulary)], dtype=torch.float32
        )
        with torch.no_grad():
            logits = self.network(features)
            probabilities = torch.softmax(logits, dim=-1)[0].tolist()

        ranked = sorted(
            zip(self.labels, probabilities), key=lambda pair: -pair[1]
        )
        label, probability = ranked[0]
        if probability < MIN_PROBABILITY:
            return None
        return Prediction(label, float(probability), tuple(ranked))

    # ---- training -----------------------------------------------------------

    def fit(
        self,
        samples: Sequence[Tuple[ReflexState, Intent]],
        *,
        epochs: int = 120,
        learning_rate: float = 0.01,
    ) -> float:
        """Fit on observed (state, tool actually used) pairs. Returns final loss.

        There is no validation split here and that is a real limitation, not
        an oversight: a personal assistant's early training set is tens of
        examples, and a held-out tenth of thirty samples measures nothing.
        Treat the returned loss as a sanity check that learning happened at
        all, not as evidence the net generalises.
        """
        if not samples:
            raise ValueError("refusing to fit on an empty sample set")

        torch = self._torch
        from torch import nn  # noqa: PLC0415

        index = {label: position for position, label in enumerate(self.labels)}
        unknown = [label for _, label in samples if label not in index]
        if unknown:
            raise ValueError(f"labels outside the output space: {sorted(set(unknown))}")

        features = torch.tensor(
            [state.to_vector(self.vocabulary) for state, _ in samples],
            dtype=torch.float32,
        )
        targets = torch.tensor([index[label] for _, label in samples], dtype=torch.long)

        self.network.train()
        optimiser = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        loss_value = 0.0
        for _ in range(int(epochs)):
            optimiser.zero_grad()
            loss = criterion(self.network(features), targets)
            loss.backward()
            optimiser.step()
            loss_value = float(loss.item())

        self.network.eval()
        self.fitted = True
        logger.info("reflex net fitted on %d samples, loss %.4f", len(samples), loss_value)
        return loss_value

    # ---- persistence --------------------------------------------------------

    def save(self, path: str) -> str:
        """Write weights plus the vocabulary and label order they assume.

        The vocabulary and labels travel with the weights deliberately. A
        checkpoint restored against a different app list is not a slightly
        worse model, it is a model reading a different vector - and it would
        fail silently rather than loudly.
        """
        import os  # noqa: PLC0415

        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        self._torch.save(
            {
                "state_dict": self.network.state_dict(),
                "vocabulary": list(self.vocabulary),
                "labels": [label.value for label in self.labels],
                "input_size": VECTOR_SIZE,
                "fitted": self.fitted,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str) -> "ReflexModel":
        torch = _torch()
        blob = torch.load(path, weights_only=False)

        if int(blob.get("input_size", -1)) != VECTOR_SIZE:
            raise ValueError(
                f"checkpoint expects an input width of {blob.get('input_size')}, "
                f"but the current layout is {VECTOR_SIZE}; retrain rather than "
                "loading a model that reads a different vector"
            )

        labels = tuple(Intent(value) for value in blob["labels"])
        model = cls(vocabulary=blob["vocabulary"], labels=labels)
        model.network.load_state_dict(blob["state_dict"])
        model.network.eval()
        model.fitted = bool(blob.get("fitted", True))
        return model
