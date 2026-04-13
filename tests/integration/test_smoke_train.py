def test_smoke_training_runs_one_epoch_on_synthetic_data() -> None:
    from neuralchessengine.training.supervised import run_smoke_train

    metrics = run_smoke_train(num_steps=2, batch_size=2)

    assert metrics["loss"] > 0.0
    assert 0.0 <= metrics["policy_top1"] <= 1.0
