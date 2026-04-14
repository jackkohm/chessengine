"""Corpus → GameHistory → joint pretrain batch path (PGN-backed)."""

from pathlib import Path

import pytest

from neuralchessengine.data.game_corpus import GameSource, load_game_corpus
from neuralchessengine.data.joint_corpus import (
    filter_corpus_records_by_source,
    game_histories_from_corpus,
    iter_joint_pretrain_batches_from_corpus,
    sample_histories_with_source_weights,
)


def test_filter_corpus_records_by_source_keeps_only_requested_labels() -> None:
    human = load_game_corpus(Path("tests/fixtures/pgn/human_games.pgn"))
    engine = load_game_corpus(Path("tests/fixtures/pgn/engine_games.pgn"))
    combined = human.games + engine.games

    filtered = filter_corpus_records_by_source(combined, {GameSource.HUMAN})
    assert len(filtered) == 1
    assert filtered[0].source is GameSource.HUMAN


def test_game_histories_from_corpus_matches_loaded_moves() -> None:
    result = load_game_corpus(Path("tests/fixtures/pgn/human_games.pgn"))
    histories = game_histories_from_corpus(result.games)
    assert len(histories) == 1
    assert histories[0].moves[0] == "e2e4"


def test_iter_joint_pretrain_batches_from_corpus_builds_real_joint_batches() -> None:
    result = load_game_corpus(Path("tests/fixtures/pgn/human_games.pgn"))
    batches = list(
        iter_joint_pretrain_batches_from_corpus(
            result.games,
            batch_size=1,
            history_len=8,
            mask_probability=0.2,
            seed=3,
            shuffle=False,
        )
    )
    assert len(batches) == 1
    batch = batches[0]
    assert batch.pretrain.board.square_tokens.shape[0] > 0
    assert batch.repetition_targets is not None
    assert batch.next_move_targets is not None


def test_sample_histories_with_source_weights_respects_fixed_rng() -> None:
    human = load_game_corpus(Path("tests/fixtures/pgn/human_games.pgn"))
    engine = load_game_corpus(Path("tests/fixtures/pgn/engine_games.pgn"))
    records = list(human.games + engine.games)

    import random

    rng_a = random.Random(123)
    rng_b = random.Random(123)
    w = {GameSource.HUMAN: 1.0, GameSource.ENGINE: 0.0}
    h_a = sample_histories_with_source_weights(records, w, n=4, rng=rng_a)
    h_b = sample_histories_with_source_weights(records, w, n=4, rng=rng_b)
    assert [g.moves[0] for g in h_a] == [g.moves[0] for g in h_b]


def test_sample_histories_with_source_weights_empty_pool_raises() -> None:
    import random

    with pytest.raises(ValueError, match="at least one"):
        sample_histories_with_source_weights((), {GameSource.HUMAN: 1.0}, n=1, rng=random.Random(0))
