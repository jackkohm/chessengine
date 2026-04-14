from neuralchessengine.pretrain.data import build_pretrain_batch


def test_build_pretrain_batch_derives_material_summary_targets() -> None:
    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    ]

    batch = build_pretrain_batch(fens, mask_probability=0.5, seed=7)

    assert batch.material_summary_targets.tolist() == [
        [8, 2, 2, 2, 1, 8, 2, 2, 2, 1],
        [3, 0, 0, 0, 0, 3, 0, 0, 0, 0],
    ]


def test_build_pretrain_batch_derives_king_safety_buckets() -> None:
    fens = ["6k1/8/8/8/7q/8/8/6K1 w - - 0 1"]

    batch = build_pretrain_batch(fens, mask_probability=0.5, seed=7)

    assert batch.king_safety_targets.tolist() == [[3, 0]]
