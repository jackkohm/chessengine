"""Helpers to turn PGN-backed `GameCorpusRecord` streams into joint pretraining batches."""

from __future__ import annotations

import random
from collections.abc import Collection, Iterator, Mapping, Sequence

from neuralchessengine.board.history import GameHistory
from neuralchessengine.data.game_corpus import GameCorpusRecord, GameSource
from neuralchessengine.pretrain.joint import JointPretrainBatch, build_joint_pretrain_batch


def filter_corpus_records_by_source(
    records: Sequence[GameCorpusRecord],
    sources: Collection[GameSource] | None,
) -> tuple[GameCorpusRecord, ...]:
    if sources is None:
        return tuple(records)
    allow = set(sources)
    return tuple(r for r in records if r.source in allow)


def game_histories_from_corpus(records: Sequence[GameCorpusRecord]) -> list[GameHistory]:
    return [r.history for r in records]


def sample_histories_with_source_weights(
    records: Sequence[GameCorpusRecord],
    weights: Mapping[GameSource, float],
    n: int,
    rng: random.Random,
) -> list[GameHistory]:
    if n < 1:
        raise ValueError("sample_histories_with_source_weights requires n >= 1")
    pool = tuple(records)
    if not pool:
        raise ValueError("sample_histories_with_source_weights requires at least one corpus record")

    def weight_for(rec: GameCorpusRecord) -> float:
        w = weights.get(rec.source)
        return float(w) if w is not None else 1.0

    mass = [weight_for(r) for r in pool]
    total = sum(mass)
    if total <= 0:
        raise ValueError("total sampling weight must be positive")
    probs = [m / total for m in mass]
    indices = rng.choices(range(len(pool)), weights=probs, k=n)
    return [pool[i].history for i in indices]


def iter_joint_pretrain_batches_from_corpus(
    records: Sequence[GameCorpusRecord],
    batch_size: int,
    *,
    history_len: int = 8,
    mask_probability: float = 0.15,
    seed: int = 0,
    sources: Collection[GameSource] | None = None,
    shuffle: bool = True,
    rng: random.Random | None = None,
) -> Iterator[JointPretrainBatch]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    filtered = filter_corpus_records_by_source(records, sources)
    histories = game_histories_from_corpus(filtered)
    if not histories:
        raise ValueError("iter_joint_pretrain_batches_from_corpus requires at least one game after filtering")

    rand = rng if rng is not None else random.Random(seed)
    order = list(range(len(histories)))
    if shuffle:
        rand.shuffle(order)

    batch_index = 0
    for start in range(0, len(order), batch_size):
        chunk = [histories[i] for i in order[start : start + batch_size]]
        yield build_joint_pretrain_batch(
            chunk,
            history_len=history_len,
            mask_probability=mask_probability,
            seed=seed + batch_index,
        )
        batch_index += 1
