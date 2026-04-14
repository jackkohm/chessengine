def test_pretrain_smoke_training_runs_on_cuda_fixture() -> None:
    from neuralchessengine.training.pretrain import run_pretrain_smoke

    metrics = run_pretrain_smoke(num_steps=2, batch_size=2)

    assert metrics["loss"] > 0.0
    assert metrics["masked_square_loss"] > 0.0
    assert metrics["legal_move_loss"] > 0.0
    assert metrics["attack_map_loss"] > 0.0
