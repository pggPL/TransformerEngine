# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import pytest
import torch

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine_torch import multi_tensor_compute_scale_inv_e8m0
from transformer_engine.pytorch import is_mxfp8_available
from transformer_engine.pytorch.optimizers.multi_tensor_apply import multi_tensor_applier


mxfp8_available, reason_for_no_mxfp8 = is_mxfp8_available(return_reason=True)


def compute_partial_amax_reference(inp, amax_rowwise, amax_colwise, h, w, start_offset):
    n = inp.view(-1).size(0)
    if n == h * w:
        full = inp.view(-1)
    else:
        full = torch.zeros(h * w, dtype=inp.dtype, device=inp.device)
        full[start_offset : start_offset + n].copy_(inp)
    full = torch.abs(full)
    _amax_rowwise, _ = torch.max(full.view(h, w // 32, 32), dim=2)
    amax_rowwise[:h, : (w // 32)].copy_(_amax_rowwise)
    _amax_colwise, _ = torch.max(full.view(h // 32, 32, w), dim=1)
    amax_colwise[: (h // 32), :w].copy_(_amax_colwise)


def partial_cast_reference(
    inp, rowwise_out, colwise_out, rowwise_inv_scale, colwise_inv_scale, h, w, start_offset
):
    rowwise_scale = ((254 - rowwise_inv_scale.int()) * 2**23).view(torch.float32)
    colwise_scale = ((254 - colwise_inv_scale.int()) * 2**23).view(torch.float32)
    n = inp.view(-1).size(0)
    if n == h * w:
        full = inp
    else:
        full = torch.empty(h * w, dtype=inp.dtype, device=inp.device)
        full[start_offset : start_offset + n].copy_(inp)
    full = full.float()
    rowwise_scale = rowwise_scale[:h, : (w // 32)].contiguous().float()
    colwise_scale = colwise_scale[: (h // 32), :w].contiguous().float()
    scaled = (full.view(-1, 32) * rowwise_scale.view(-1, 1)).view(-1)
    rowwise_out.copy_(
        scaled[start_offset : start_offset + n].to(torch.float8_e4m3fn).view(rowwise_out.dtype)
    )
    scaled = (full.view(h // 32, 32, w) * colwise_scale.view(h // 32, 1, w)).view(-1)
    colwise_out.copy_(
        scaled[start_offset : start_offset + n].to(torch.float8_e4m3fn).view(colwise_out.dtype)
    )


def run_one_case(n, h, w, start_offset):
    inp = torch.randn(n, dtype=torch.bfloat16, device="cuda")

    rowwise_padding = [128, 4]
    colwise_padding = [4, 128]

    def _pad(x, padding):
        return (x + padding - 1) // padding * padding

    rowwise_shape = [_pad(h, rowwise_padding[0]), _pad(w // 32, rowwise_padding[1])]
    colwise_shape = [_pad(h // 32, colwise_padding[0]), _pad(w, colwise_padding[1])]

    # Partial amax cuda kernel
    amax_rowwise = torch.zeros(*rowwise_shape, dtype=inp.dtype, device=inp.device)
    amax_colwise = torch.zeros(*colwise_shape, dtype=inp.dtype, device=inp.device)
    tex.mxfp8_scaling_compute_partial_amax(inp, amax_rowwise, amax_colwise, h, w, start_offset)

    # Partial amax pytorch reference
    amax_rowwise_ref = torch.zeros(*rowwise_shape, dtype=inp.dtype, device=inp.device)
    amax_colwise_ref = torch.zeros(*colwise_shape, dtype=inp.dtype, device=inp.device)
    compute_partial_amax_reference(inp, amax_rowwise_ref, amax_colwise_ref, h, w, start_offset)

    # Check partial amax
    torch.testing.assert_close(amax_rowwise, amax_rowwise_ref, atol=0, rtol=0)
    torch.testing.assert_close(amax_colwise, amax_colwise_ref, atol=0, rtol=0)

    # Calculate scales and scale_invs
    scale_inv_rowwise = torch.empty_like(amax_rowwise).to(torch.uint8)
    scale_inv_colwise = torch.empty_like(amax_colwise).to(torch.uint8)
    multi_tensor_applier(
        multi_tensor_compute_scale_inv_e8m0,
        None,
        [
            [amax_rowwise, amax_colwise],
            [scale_inv_rowwise, scale_inv_colwise],
        ],
    )

    # Partial cast cuda kernel
    output_rowwise = torch.empty_like(inp).to(torch.uint8)
    output_colwise = torch.empty_like(inp).to(torch.uint8)
    tex.mxfp8_scaling_partial_cast(
        inp,
        output_rowwise,
        output_colwise,
        scale_inv_rowwise,
        scale_inv_colwise,
        h,
        w,
        start_offset,
    )

    # Partial cast pytorch reference
    output_rowwise_ref = torch.empty_like(inp).to(torch.uint8)
    output_colwise_ref = torch.empty_like(inp).to(torch.uint8)
    partial_cast_reference(
        inp,
        output_rowwise_ref,
        output_colwise_ref,
        scale_inv_rowwise,
        scale_inv_colwise,
        h,
        w,
        start_offset,
    )

    # Check partial cast results
    torch.testing.assert_close(output_rowwise, output_rowwise_ref, atol=0, rtol=0)
    torch.testing.assert_close(output_colwise, output_colwise_ref, atol=0, rtol=0)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
def test_mxfp8_scaling_partial_cast():
    torch.cuda.manual_seed(1234)

    run_one_case(0, 64, 64, 0)
    run_one_case(3, 32, 64, 31)
    run_one_case(64 * 64 - 2, 64, 64, 1)
    run_one_case(16384 * 6144, 16384, 6144, 0)
    run_one_case(32768, 256, 128, 0)
    run_one_case(131072, 768, 256, 0)
    run_one_case(65536, 768, 256, 131072)
    run_one_case(98304, 128, 768, 0)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("with_columnwise", [False, True])
@pytest.mark.parametrize(
    "h,w,bounds",
    [
        # Shard boundaries inside a row, on a row, and on a 32-row tile.
        (256, 384, [0, 5, 384 * 31 + 7, 384 * 64, 384 * 64 + 1, 384 * 200 + 100, 256 * 384]),
        # Shards inside one row tile, an empty shard, and one shard across many tiles.
        (128, 2048, [0, 0, 100, 2048 * 32, 2048 * 33 - 1, 128 * 2048]),
        # Columns that do not fill a 128-column tile.
        (64, 96, [0, 1000, 64 * 96]),
    ],
)
def test_mxfp8_partial_kernels_sharded(h, w, bounds, with_columnwise):
    """Each rank's shard writes the amaxes of every matrix row, zero outside the shard, and
    leaves the padding and the output outside the shard untouched."""
    torch.cuda.manual_seed(1234)
    full = torch.randn(h * w, dtype=torch.bfloat16, device="cuda")
    blocks_x = (w + 127) // 128
    sentinel = 7.0

    def _pad(x, padding):
        return (x + padding - 1) // padding * padding

    row_shape = [_pad(h, 128), _pad(w // 32, 4)]
    col_shape = [_pad(h // 32, 4), _pad(w, 128)]
    scales = torch.randint(110, 135, row_shape, dtype=torch.uint8, device="cuda")
    col_scales = torch.randint(110, 135, col_shape, dtype=torch.uint8, device="cuda")
    for start, end in zip(bounds[:-1], bounds[1:]):
        inp = full[start:end]
        row = torch.full(row_shape, sentinel, dtype=inp.dtype, device="cuda")
        col = torch.full(col_shape, sentinel, dtype=inp.dtype, device="cuda")
        omitted = col.flatten()[:0].view(0, 0)
        tex.mxfp8_scaling_compute_partial_amax(
            inp, row, col if with_columnwise else omitted, h, w, start
        )

        row_ref = torch.full_like(row, sentinel)
        col_ref = torch.full_like(col, sentinel)
        row_ref[:h, : blocks_x * 4] = 0
        col_ref[: h // 32, : blocks_x * 128] = 0
        compute_partial_amax_reference(inp, row_ref, col_ref, h, w, start)
        torch.testing.assert_close(row, row_ref, atol=0, rtol=0)
        if with_columnwise:
            torch.testing.assert_close(col, col_ref, atol=0, rtol=0)
        else:
            assert (col == sentinel).all()

        out_row_full = torch.full((h * w,), 0x5A, dtype=torch.uint8, device="cuda")
        out_col_full = torch.full_like(out_row_full, 0x5A)
        out_row, out_col = out_row_full[start:end], out_col_full[start:end]
        tex.mxfp8_scaling_partial_cast(
            inp,
            out_row,
            out_col if with_columnwise else out_col[:0],
            scales,
            col_scales if with_columnwise else omitted,
            h,
            w,
            start,
        )
        out_row_ref, out_col_ref = torch.empty_like(out_row), torch.empty_like(out_col)
        partial_cast_reference(inp, out_row_ref, out_col_ref, scales, col_scales, h, w, start)
        torch.testing.assert_close(out_row, out_row_ref, atol=0, rtol=0)
        if with_columnwise:
            torch.testing.assert_close(out_col, out_col_ref, atol=0, rtol=0)
        else:
            assert (out_col == 0x5A).all()
        for out_full in (out_row_full, out_col_full):
            assert (out_full[:start] == 0x5A).all() and (out_full[end:] == 0x5A).all()


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("offset,length", [(0, 0), (31, 3), (1, 4094)])
@pytest.mark.parametrize("with_columnwise_scales", [False, True])
def test_rowwise_partial_kernels(offset, length, with_columnwise_scales):
    inp = torch.randn(length, device="cuda", dtype=torch.bfloat16)
    row = torch.zeros((128, 4), device="cuda", dtype=inp.dtype)
    ref = torch.zeros_like(row)
    col = torch.zeros((4, 128), device="cuda", dtype=inp.dtype)
    # The PyTorch extension must normalize empty views with backing storage.
    omitted = col.flatten()[:0].view(0, 0)
    tex.mxfp8_scaling_compute_partial_amax(inp, row, omitted, 64, 64, offset)
    tex.mxfp8_scaling_compute_partial_amax(inp, ref, col, 64, 64, offset)
    torch.testing.assert_close(row, ref, rtol=0, atol=0)
    scales = torch.full((128, 4), 127, dtype=torch.uint8, device="cuda")
    columnwise_scales = (
        torch.full((4, 128), 126, dtype=torch.uint8, device="cuda")
        if with_columnwise_scales
        else scales.flatten()[:0].view(0, 0)
    )
    out = torch.empty(length, dtype=torch.uint8, device="cuda")
    tex.mxfp8_scaling_partial_cast(inp, out, out[:0], scales, columnwise_scales, 64, 64, offset)
    torch.testing.assert_close(out, inp.to(torch.float8_e4m3fn).view(torch.uint8), rtol=0, atol=0)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
def test_mxfp8_partial_cast_requires_columnwise_scales():
    inp = torch.randn(3, device="cuda", dtype=torch.bfloat16)
    row = torch.empty(3, device="cuda", dtype=torch.uint8)
    col = torch.empty_like(row)
    scales = torch.full((128, 4), 127, device="cuda", dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="Columnwise output requires columnwise scales"):
        tex.mxfp8_scaling_partial_cast(
            inp, row, col, scales, scales.flatten()[:0].view(0, 0), 64, 64, 31
        )


def test_mxfp8_partial_kernels_large_input_index():
    rows, cols = 65536, 65536
    start_offset = 1 << 31
    inp = torch.full((128,), 42.0, dtype=torch.bfloat16, device="cuda")
    amax_rowwise = torch.empty((rows, cols // 32), dtype=torch.bfloat16, device="cuda")
    amax_colwise = torch.empty((rows // 32, cols), dtype=torch.bfloat16, device="cuda")

    tex.mxfp8_scaling_compute_partial_amax(
        inp, amax_rowwise, amax_colwise, rows, cols, start_offset
    )
    expected_row = torch.full((4,), 42.0, dtype=torch.bfloat16, device="cuda")
    expected_col = torch.full((128,), 42.0, dtype=torch.bfloat16, device="cuda")
    torch.testing.assert_close(amax_rowwise[32768, :4], expected_row, rtol=0, atol=0)
    torch.testing.assert_close(amax_colwise[1024, :128], expected_col, rtol=0, atol=0)

    del amax_rowwise, amax_colwise
    scale_inv_rowwise = torch.full((rows, cols // 32), 127, dtype=torch.uint8, device="cuda")
    scale_inv_colwise = torch.full((rows // 32, cols), 127, dtype=torch.uint8, device="cuda")
    out_rowwise = torch.zeros(128, dtype=torch.uint8, device="cuda")
    out_colwise = torch.zeros(128, dtype=torch.uint8, device="cuda")
    tex.mxfp8_scaling_partial_cast(
        inp,
        out_rowwise,
        out_colwise,
        scale_inv_rowwise,
        scale_inv_colwise,
        rows,
        cols,
        start_offset,
    )
    expected_fp8 = inp.to(torch.float8_e4m3fn).view(torch.uint8)
    torch.testing.assert_close(out_rowwise, expected_fp8, rtol=0, atol=0)
    torch.testing.assert_close(out_colwise, expected_fp8, rtol=0, atol=0)


def test_mxfp8_partial_kernels_large_output_index():
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 6 * 1024**3:
        pytest.skip("Insufficient GPU memory for >2^31-element amax buffer")

    rows, cols = 1048608, 65536
    row_idx = 1048576
    start_offset = row_idx * cols
    inp = torch.full((128,), 42.0, dtype=torch.bfloat16, device="cuda")
    amax_rowwise = torch.empty((1048704, 2048), dtype=torch.bfloat16, device="cuda")
    omitted = torch.empty((0, 0), dtype=torch.bfloat16, device="cuda")

    tex.mxfp8_scaling_compute_partial_amax(inp, amax_rowwise, omitted, rows, cols, start_offset)
    torch.cuda.synchronize()
    expected = torch.full((4,), 42.0, dtype=torch.bfloat16, device="cuda")
    torch.testing.assert_close(amax_rowwise[row_idx, :4], expected, rtol=0, atol=0)
    torch.testing.assert_close(
        amax_rowwise[0, :4], torch.zeros(4, dtype=torch.bfloat16, device="cuda"), rtol=0, atol=0
    )

    del amax_rowwise
    scale_inv_rowwise = torch.full((1048704, 2048), 127, dtype=torch.uint8, device="cuda")
    out_rowwise = torch.zeros(128, dtype=torch.uint8, device="cuda")
    tex.mxfp8_scaling_partial_cast(
        inp,
        out_rowwise,
        out_rowwise[:0],
        scale_inv_rowwise,
        torch.empty((0, 0), dtype=torch.uint8, device="cuda"),
        rows,
        cols,
        start_offset,
    )
    torch.cuda.synchronize()
    expected_fp8 = inp.to(torch.float8_e4m3fn).view(torch.uint8)
    torch.testing.assert_close(out_rowwise, expected_fp8, rtol=0, atol=0)


def test_mxfp8_partial_kernels_host_checks():
    inp = torch.ones(4, dtype=torch.bfloat16, device="cuda")
    amax_row = torch.zeros((128, 4), dtype=torch.bfloat16, device="cuda")
    omitted_bf16 = torch.empty((0, 0), dtype=torch.bfloat16, device="cuda")
    scales = torch.full((128, 4), 127, dtype=torch.uint8, device="cuda")
    omitted_u8 = torch.empty((0, 0), dtype=torch.uint8, device="cuda")
    out = torch.empty(4, dtype=torch.uint8, device="cuda")

    for rows, cols, start_offset in [
        (-32, 64, 0),
        (64, -32, 0),
        (64, 64, 64 * 64 - 2),
        (64, 64, (1 << 64) - 1),
    ]:
        with pytest.raises(RuntimeError):
            tex.mxfp8_scaling_compute_partial_amax(
                inp, amax_row, omitted_bf16, rows, cols, start_offset
            )
        with pytest.raises(RuntimeError):
            tex.mxfp8_scaling_partial_cast(
                inp, out, out[:0], scales, omitted_u8, rows, cols, start_offset
            )


def _fp8_block_scaling_amax_ref(inp, h, w, start_offset):
    full = torch.zeros(h * w, dtype=torch.float32, device=inp.device)
    full[start_offset : start_offset + inp.numel()].copy_(inp.float().abs())
    full = full.view(h, w)
    blocks_y = (h + 127) // 128
    blocks_x = (w + 127) // 128
    ref = torch.zeros((blocks_y, blocks_x), dtype=torch.float32, device=inp.device)
    for ty in range(blocks_y):
        for tx in range(blocks_x):
            tile = full[ty * 128 : min((ty + 1) * 128, h), tx * 128 : min((tx + 1) * 128, w)]
            ref[ty, tx] = tile.max()
    return ref


@pytest.mark.parametrize(
    "h,w,start_offset,length,layout",
    [
        (300, 400, 150, 70000, "row_major"),
        (300, 400, 150, 70000, "col_major"),
        (300, 400, 150, 70000, "padded_row_major"),
        (64, 256, 33, 5000, "unit_h_zero_stride"),
        (256, 64, 33, 5000, "unit_w_zero_stride"),
        (64, 64, 17, 1000, "unit_both_zero_stride"),
    ],
)
def test_fp8_block_scaling_partial_amax_layouts(h, w, start_offset, length, layout):
    torch.cuda.manual_seed(1234)
    inp = torch.randn(length, dtype=torch.float32, device="cuda")
    blocks_y = (h + 127) // 128
    blocks_x = (w + 127) // 128

    if layout == "row_major":
        amax = torch.full((blocks_y, blocks_x), -1.0, dtype=torch.float32, device="cuda")
    elif layout == "col_major":
        amax = torch.full((blocks_x, blocks_y), -1.0, dtype=torch.float32, device="cuda").t()
    elif layout == "padded_row_major":
        buf = torch.full((blocks_y, blocks_x + 3), -1.0, dtype=torch.float32, device="cuda")
        amax = buf[:, :blocks_x]
    elif layout == "unit_h_zero_stride":
        buf = torch.full((blocks_x,), -1.0, dtype=torch.float32, device="cuda")
        amax = buf.as_strided((1, blocks_x), (0, 1))
    elif layout == "unit_w_zero_stride":
        buf = torch.full((blocks_y,), -1.0, dtype=torch.float32, device="cuda")
        amax = buf.as_strided((blocks_y, 1), (1, 0))
    else:
        buf = torch.full((1,), -1.0, dtype=torch.float32, device="cuda")
        amax = buf.as_strided((1, 1), (0, 0))

    tex.fp8_block_scaling_compute_partial_amax(inp, amax, h, w, start_offset, 128)
    ref = _fp8_block_scaling_amax_ref(inp, h, w, start_offset)
    torch.testing.assert_close(amax, ref, rtol=0, atol=0)


def test_fp8_block_scaling_partial_amax_host_checks():
    inp = torch.ones(4, dtype=torch.float32, device="cuda")
    amax = torch.zeros((2, 2), dtype=torch.float32, device="cuda")

    for h, w, start_offset in [
        (0, 128, 0),
        (128, 0, 0),
        (1 << 40, 1 << 40, 0),
        (128, 128, 128 * 128),
        (128, 128, 128 * 128 - 2),
        (128, 128, (1 << 64) - 1),
    ]:
        with pytest.raises(RuntimeError):
            tex.fp8_block_scaling_compute_partial_amax(inp, amax, h, w, start_offset, 128)

    buf = torch.zeros(16, dtype=torch.float32, device="cuda")
    for h, w, shape, stride in [
        (256, 128, (2, 1), (0, 0)),
        (128, 256, (1, 2), (0, 0)),
        (128, 256, (1, 2), (1, 0)),
        (256, 256, (2, 2), (0, 1)),
        (256, 256, (2, 2), (1, 0)),
        (256, 256, (2, 2), (1, 1)),
        (256, 384, (2, 3), (2, 1)),
        (384, 256, (3, 2), (1, 2)),
    ]:
        aliased = buf.as_strided(shape, stride)
        with pytest.raises(RuntimeError, match="amax strides must not alias"):
            tex.fp8_block_scaling_compute_partial_amax(inp, aliased, h, w, 0, 128)


def test_fp8_block_scaling_partial_cast_host_checks_and_broadcast_scale():
    inp = torch.ones(4, dtype=torch.float32, device="cuda")
    out = torch.empty(4, dtype=torch.uint8, device="cuda")
    scale = torch.ones((2, 2), dtype=torch.float32, device="cuda")

    for h, w, start_offset in [
        (0, 128, 0),
        (128, 0, 0),
        (1 << 40, 1 << 40, 0),
        (128, 128, 128 * 128),
        (128, 128, 128 * 128 - 2),
        (128, 128, (1 << 64) - 1),
    ]:
        with pytest.raises(RuntimeError):
            tex.fp8_block_scaling_partial_cast(
                inp, out, scale, h, w, start_offset, 128, te.DType.kFloat8E4M3
            )

    full_inp = torch.full((256 * 256,), 3.0, dtype=torch.float32, device="cuda")
    full_out = torch.empty(256 * 256, dtype=torch.uint8, device="cuda")
    broadcast_scale = torch.full((1,), 2.0, dtype=torch.float32, device="cuda").as_strided(
        (2, 2), (0, 0)
    )
    tex.fp8_block_scaling_partial_cast(
        full_inp, full_out, broadcast_scale, 256, 256, 0, 128, te.DType.kFloat8E4M3
    )
    expected = (full_inp * 2.0).to(torch.float8_e4m3fn).view(torch.uint8)
    torch.testing.assert_close(full_out, expected, rtol=0, atol=0)
