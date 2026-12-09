# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

import unittest
from unittest.mock import Mock

from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor.experimental._attention import (
    _cp_options,
    _disable_context_parallel_dispatcher,
    _RotateMethod,
)

from torchtitan.config.configs import ParallelismConfig
from torchtitan.distributed.context_parallel import apply_cp_to_forward
from torchtitan.models.common.attention import FlexAttention, ScaledDotProductAttention


def _cp_mesh():
    mesh = Mock(spec=DeviceMesh)
    mesh.ndim = 1
    mesh.mesh_dim_names = ("cp",)
    mesh.size.return_value = 2
    mesh.get_local_rank.return_value = 0
    return mesh


class TestContextParallelRotateMethod(unittest.TestCase):
    def setUp(self):
        self.addCleanup(_disable_context_parallel_dispatcher)
        original = _cp_options.rotate_method
        self.addCleanup(setattr, _cp_options, "rotate_method", original)

    def _apply_sdpa(self, **kwargs):
        module = ScaledDotProductAttention(ScaledDotProductAttention.Config())
        apply_cp_to_forward([module], _cp_mesh(), **kwargs)

    def test_default_keeps_pytorch_all_gather_rotation(self):
        self._apply_sdpa()
        self.assertIs(_cp_options.rotate_method, _RotateMethod.ALL_GATHER)

    def test_alltoall_selects_per_shard_rotation(self):
        self._apply_sdpa(rotate_method="alltoall")
        self.assertIs(_cp_options.rotate_method, _RotateMethod.ALL_TO_ALL)

    def test_flex_attention_rejects_alltoall(self):
        module = FlexAttention(FlexAttention.Config())
        with self.assertRaisesRegex(ValueError, "FlexAttention"):
            apply_cp_to_forward([module], _cp_mesh(), rotate_method="alltoall")
        self.assertIs(_cp_options.rotate_method, _RotateMethod.ALL_GATHER)

    def test_config_rejects_unknown_rotate_method(self):
        with self.assertRaisesRegex(ValueError, "context_parallel_rotate_method"):
            ParallelismConfig(context_parallel_rotate_method="ring")

    def test_config_accepts_both_rotate_methods(self):
        for method in ("allgather", "alltoall"):
            with self.subTest(method=method):
                config = ParallelismConfig(context_parallel_rotate_method=method)
                self.assertEqual(config.context_parallel_rotate_method, method)


if __name__ == "__main__":
    unittest.main()
