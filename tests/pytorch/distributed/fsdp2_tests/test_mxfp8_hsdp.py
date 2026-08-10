# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""MXFP8 persistent-weight coverage for HSDP with a trivial shard dimension."""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from fsdp2_utils import restore_custom_attrs, save_custom_attrs
from torch.distributed._composable.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

import transformer_engine.pytorch as te
from transformer_engine.common.recipe import MXFP8BlockScaling
from transformer_engine.pytorch import QuantizedTensor


def test_mxfp8_fused_adam_hsdp_trivial_shard():
    """Persistent MXFP8 weights train with HSDP (replicate=N, shard=1)."""
    world_size = dist.get_world_size()
    assert world_size >= 2
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    recipe = MXFP8BlockScaling()

    with te.quantized_model_init(
        enabled=True,
        recipe=recipe,
        param_storage="mxfp8",
        allow_fallback=False,
    ):
        model = torch.nn.Sequential(
            *[
                te.TransformerLayer(
                    hidden_size=256,
                    ffn_hidden_size=1024,
                    num_attention_heads=8,
                    fuse_qkv_params=True,
                    params_dtype=torch.bfloat16,
                    hidden_dropout=0.0,
                    attention_dropout=0.0,
                    device="meta",
                )
                for _ in range(2)
            ]
        )

    mesh = init_device_mesh(
        "cuda",
        (world_size, 1),
        mesh_dim_names=("replicate", "shard"),
    )
    custom_attrs = save_custom_attrs(model)
    for child in model.children():
        fully_shard(child, mesh=mesh)
    fully_shard(model, mesh=mesh)
    for module in model.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    restore_custom_attrs(model, custom_attrs)

    assert all(isinstance(param, DTensor) for param in model.parameters())
    assert any(
        isinstance(param._local_tensor, QuantizedTensor) for param in model.parameters()
    )

    optimizer = te.optimizers.FusedAdam(
        model.parameters(),
        lr=1e-3,
        master_weights=True,
        master_weight_dtype=torch.float32,
    )
    x = torch.randn(32, 2, 256, device=device, dtype=torch.bfloat16)
    target = torch.zeros_like(x, dtype=torch.float32)
    losses = []
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        with te.autocast(enabled=True, recipe=recipe):
            output = model(x)
        loss = F.mse_loss(output.float(), target)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < losses[0]
    assert any(
        isinstance(param._local_tensor, QuantizedTensor) for param in model.parameters()
    )
