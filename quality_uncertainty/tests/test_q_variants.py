from __future__ import annotations

import numpy as np
import torch

from quality_uncertainty.q_variant_models import build_q_model
from quality_uncertainty.train_q_variant import (
    equivalent_augmentation,
    update_ema,
)


def test_all_variant_interfaces():
    inputs = torch.randn(3, 20, 16)
    for version in ("v1", "v2", "v3", "v4", "v5", "v6"):
        model = build_q_model(version, 16)
        output = model(inputs)
        assert output["q_motion"].shape == (3, 20)
        assert output["q_geometry"].shape == (3, 20)
        assert torch.all((output["q_motion"] >= 0) & (output["q_motion"] <= 1))
        assert torch.all(
            (output["q_geometry"] >= 0) & (output["q_geometry"] <= 1)
        )


def test_v4_uses_identical_shared_quality():
    output = build_q_model("v4", 16)(torch.randn(2, 20, 16))
    torch.testing.assert_close(output["q_motion"], output["q_geometry"])
    assert "q_shared" in output["aux"]


def test_v5_auxiliary_heads_are_training_only_outputs():
    output = build_q_model("v5", 16)(torch.randn(2, 20, 16))
    assert output["aux"]["type_logits"].shape == (2, 8)
    assert output["aux"]["severity_logits"].shape == (2, 4)
    assert output["q_motion"].shape == (2, 20)


def test_equivalent_augmentation_preserves_shape_and_finiteness():
    inputs = torch.randn(4, 4, 20, 16)
    mean = torch.zeros(1, 1, 1, 16)
    std = torch.ones(1, 1, 1, 16)
    augmented = equivalent_augmentation(inputs, mean, std)
    assert augmented.shape == inputs.shape
    assert torch.isfinite(augmented).all()


def test_ema_teacher_has_no_gradients():
    student = build_q_model("v1", 16)
    teacher = build_q_model("v1", 16)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    before = [parameter.clone() for parameter in teacher.parameters()]
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(1.0)
    update_ema(teacher, student, decay=0.5)
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, teacher.parameters())
    )
