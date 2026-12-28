# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest
import torch

from pypto_serving.model.deepseek_v41.visual_layout import ImageGrid, ImageBoundaryEmbeddings, assemble_image_embeddings


def test_image_layout_includes_learned_boundaries_in_reading_order():
    grid = ImageGrid(2, 2)
    aligned = torch.tensor([[1., 2.], [3., 4.], [5., 6.], [7., 8.]])
    boundaries = ImageBoundaryEmbeddings(torch.tensor([10., 11.]), torch.tensor([20., 21.]), torch.tensor([30., 31.]))
    result = assemble_image_embeddings(grid, aligned, boundaries)
    assert grid.token_types() == (0, 1, 1, 2, 1, 1, 2, 3)
    assert torch.equal(result, torch.tensor([
        [10., 11.], [1., 2.], [3., 4.], [20., 21.], [5., 6.], [7., 8.], [20., 21.], [30., 31.],
    ]))
    assert torch.equal(aligned, torch.tensor([[1., 2.], [3., 4.], [5., 6.], [7., 8.]]))


@pytest.mark.parametrize("height,width", [(0, 2), (2, 0), (-1, 1), (1, 1022), (True, 1)])
def test_invalid_image_grid_rejected(height, width):
    with pytest.raises(ValueError):
        ImageGrid(height, width)


def test_image_layout_rejects_missing_aligner_rows():
    boundaries = ImageBoundaryEmbeddings(*(torch.ones(2) for _ in range(3)))
    with pytest.raises(ValueError):
        assemble_image_embeddings(ImageGrid(2, 2), torch.ones(3, 2), boundaries)


def test_image_layout_rejects_boundary_dtype_mismatch():
    boundaries = ImageBoundaryEmbeddings(*(torch.ones(2, dtype=torch.bfloat16) for _ in range(3)))
    with pytest.raises(ValueError):
        assemble_image_embeddings(ImageGrid(1, 1), torch.ones(1, 2), boundaries)


@pytest.mark.parametrize("size", [(544, 544), (10000, 10000), (1, 100000), (100000, 1), (37, 91)])
def test_patch_plan_obeys_token_and_patch_limits(size):
    from pypto_serving.model.deepseek_v41.image_preprocess import plan_image

    plan = plan_image(*size)
    assert plan.pixel_height % 14 == plan.pixel_width % 14 == 0
    assert 0 < plan.grid.token_count <= 1024


def test_patch_normalization_and_channel_order():
    from PIL import Image
    from pypto_serving.model.deepseek_v41.image_preprocess import prepare_image

    with Image.new("RGB", (560, 560), (255, 0, 127)) as image:
        patches, plan = prepare_image(image)
    assert patches.shape == (1600, 3, 14, 14)
    assert patches.dtype == torch.bfloat16
    assert torch.all(patches[:, 0] == 1)
    assert torch.all(patches[:, 1] == -1)
    assert torch.all(patches[:, 2] == torch.tensor((127 / 255 - .5) / .5, dtype=torch.bfloat16))
    assert plan.grid == ImageGrid(14, 14)
