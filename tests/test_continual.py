import pytest
import torch
from torch import nn

from evox.data.schemas import MultimodalSample
from evox.learning import ContinualLearningEngine, EWC, ReplayBuffer, RetentionMetrics, lwf_distillation_loss


def sample(i):
    return MultimodalSample(sample_id=str(i), modality="text", text=f"text {i}")


def test_replay_is_seeded_bounded_and_train_only():
    a, b = ReplayBuffer(3, 4), ReplayBuffer(3, 4)
    for i in range(10):
        a.add(sample(i), i)
        b.add(sample(i), i)
    assert len(a) == 3
    assert [x[1] for x in a.sample(3)] == [x[1] for x in b.sample(3)]
    with pytest.raises(ValueError):
        a.add(sample(11), 11, split="test")
    c = ReplayBuffer(3, 9)
    c.load_state_dict(a.state_dict())
    assert c.sample(3) == a.sample(3)


def test_ewc_penalty_and_checkpoint_roundtrip():
    model = nn.Linear(2, 2)
    ewc = EWC(model, strength=2)
    batches = [(torch.ones(3, 2), torch.tensor([0, 1, 0]))]
    ewc.estimate(model, batches, lambda m, x: nn.functional.cross_entropy(m(x[0]), x[1]))
    assert torch.isfinite(ewc.penalty(model))
    with torch.no_grad():
        model.weight.add_(1)
    assert ewc.penalty(model) > 0
    restored = EWC(model)
    restored.load_state_dict(ewc.state_dict(), model)
    torch.testing.assert_close(restored.penalty(model), ewc.penalty(model))


def test_lwf_and_retention_metrics():
    logits = torch.tensor([[2., 0.]])
    assert lwf_distillation_loss(logits, logits, 2).item() == pytest.approx(0, abs=1e-6)
    with pytest.raises(ValueError):
        lwf_distillation_loss(logits, logits[:, :1])
    summary = RetentionMetrics([[.8], [.7, .6]], [.5, .4]).summary()
    assert summary["average_accuracy"] == pytest.approx(.65)
    assert summary["forgetting"] == pytest.approx([.1, 0])
    assert summary["backward_transfer"] == pytest.approx(-.05)
    assert summary["forward_transfer"] == pytest.approx(.25)


def test_task_sequence_dispatch():
    engine = ContinualLearningEngine("finetune")
    assert engine.run_task("one", lambda task, replay, ewc: (task, replay, ewc)) == ("one", None, None)
    with pytest.raises(ValueError):
        engine.run_task("one", lambda *_: None)


def test_continual_learning_config_yaml():
    from evox.learning.continual import ContinualLearningConfig

    cfg = ContinualLearningConfig.from_yaml("configs/continual_learning.yaml")
    assert cfg.enabled is True
    assert cfg.strategy == "replay_ewc"
    assert cfg.replay_capacity == 500
    assert cfg.ewc_strength == 1000.0
    assert len(cfg.task_sequence) == 2


def test_training_engine_with_ewc_and_lwf(tmp_path):
    import copy
    from evox.training import TrainingConfig, TrainingEngine

    train_cfg = TrainingConfig.from_dict(
        {
            "dataset_name": "toy",
            "task_name": "continual_test",
            "target_source": "text",
            "seed": 42,
            "device": "cpu",
            "epochs": 1,
            "batch_size": 2,
            "checkpoint_dir": str(tmp_path / "ckpt"),
            "model": {
                "modalities": ["text"],
                "embedding_dim": 8,
                "text_vocab_size": 20,
                "text_embedding_dim": 8,
                "text_feature_dim": 8,
                "text_max_length": 4,
                "text_num_heads": 2,
                "text_num_layers": 1,
                "text_feedforward_dim": 16,
            },
            "num_classes": 2,
        }
    )
    base_engine = TrainingEngine(train_cfg)
    teacher = copy.deepcopy(base_engine.model)
    ewc = EWC(base_engine.model, strength=10.0)
    cl_engine = TrainingEngine(
        train_cfg,
        model=base_engine.model,
        ewc=ewc,
        lwf_teacher=teacher,
        lwf_temperature=2.0,
        lwf_weight=0.5,
    )
    assert cl_engine.ewc is ewc
    assert cl_engine.lwf_teacher is teacher
    assert all(not p.requires_grad for p in cl_engine.lwf_teacher.parameters())
