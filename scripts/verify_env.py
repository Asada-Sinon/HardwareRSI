#!/usr/bin/env python3
"""Environment verification suite for Hardware RSI (NVIDIA Warp + PyTorch GPU).

Runs 4 mandatory checks:
  1. PyTorch CUDA availability & GPU matrix computation
  2. NVIDIA Warp GPU initialization & JIT kernel execution
  3. PyTorch <-> Warp zero-copy end-to-end autodiff (analytical vs finite-diff gradcheck)
  4. Headless Matplotlib (Agg) + imageio MP4 & GIF rendering/export with cleanup
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import warp as wp


# ---------------------------------------------------------------------------
# Warp kernels
# ---------------------------------------------------------------------------
@wp.kernel
def jit_test_kernel(a: wp.array(dtype=float), b: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = a[i] * a[i] + 2.0 * a[i] * b[i] + wp.sin(b[i])


@wp.kernel
def coupled_nonlinear_f64(
    x: wp.array(dtype=wp.float64),
    w: wp.array(dtype=wp.float64),
    n: int,
    y: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    j = (i + 1) % n
    xi = x[i]
    xj = x[j]
    wi = w[i]
    y[i] = wp.sin(xi * wi) + wp.float64(0.5) * xi * xi * wi + wp.float64(0.25) * xj * wi * wi


@wp.kernel
def coupled_nonlinear_f32(
    x: wp.array(dtype=wp.float32),
    w: wp.array(dtype=wp.float32),
    n: int,
    y: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    j = (i + 1) % n
    xi = x[i]
    xj = x[j]
    wi = w[i]
    y[i] = wp.sin(xi * wi) + wp.float32(0.5) * xi * xi * wi + wp.float32(0.25) * xj * wi * wi


class WarpCoupledOp(torch.autograd.Function):
    """Minimal zero-copy PyTorch <-> Warp autograd.Function using wp.Tape."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = w.contiguous()
        if not x_c.is_cuda or not w_c.is_cuda:
            raise RuntimeError("Inputs must be CUDA tensors.")
        if x_c.dtype != w_c.dtype:
            raise RuntimeError("Inputs must have matching dtypes.")

        kernel = coupled_nonlinear_f64 if x_c.dtype == torch.float64 else coupled_nonlinear_f32
        wp_dtype = wp.dtype_from_torch(x_c.dtype)
        wp_dev = wp.device_from_torch(x_c.device)
        stream = wp.stream_from_torch(x_c.device)

        # Pass explicit grad buffers so wp.from_torch does not alias t.grad
        # (which would otherwise cause double-accumulation with torch.autograd).
        wp_x = wp.from_torch(
            x_c,
            dtype=wp_dtype,
            requires_grad=True,
            grad=wp.zeros(x_c.shape, dtype=wp_dtype, device=wp_dev),
        )
        wp_w = wp.from_torch(
            w_c,
            dtype=wp_dtype,
            requires_grad=True,
            grad=wp.zeros(w_c.shape, dtype=wp_dtype, device=wp_dev),
        )
        wp_y = wp.zeros(x_c.shape, dtype=wp_dtype, device=wp_dev, requires_grad=True)

        assert wp_x.ptr == x_c.data_ptr(), "wp.from_torch(x) is not zero-copy!"
        assert wp_w.ptr == w_c.data_ptr(), "wp.from_torch(w) is not zero-copy!"

        tape = wp.Tape()
        with wp.ScopedStream(stream):
            with tape:
                wp.launch(
                    kernel=kernel,
                    dim=x_c.numel(),
                    inputs=[wp_x, wp_w, x_c.numel()],
                    outputs=[wp_y],
                    device=wp_dev,
                )

        y = wp.to_torch(wp_y, requires_grad=False)
        assert y.data_ptr() == wp_y.ptr, "wp.to_torch(y) is not zero-copy!"

        ctx.tape = tape
        ctx.wp_x = wp_x
        ctx.wp_w = wp_w
        ctx.wp_y = wp_y
        ctx.device = x_c.device
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_out_c = grad_output.contiguous()
        stream = wp.stream_from_torch(ctx.device)
        wp_grad_y = wp.from_torch(grad_out_c, requires_grad=False)
        assert wp_grad_y.ptr == grad_out_c.data_ptr(), "wp.from_torch(grad_output) is not zero-copy!"

        with wp.ScopedStream(stream):
            ctx.tape.zero()
            ctx.tape.backward(grads={ctx.wp_y: wp_grad_y})

        grad_x_view = wp.to_torch(ctx.wp_x.grad, requires_grad=False)
        grad_w_view = wp.to_torch(ctx.wp_w.grad, requires_grad=False)
        assert grad_x_view.data_ptr() == ctx.wp_x.grad.ptr, "wp.to_torch(grad_x) is not zero-copy!"
        assert grad_w_view.data_ptr() == ctx.wp_w.grad.ptr, "wp.to_torch(grad_w) is not zero-copy!"
        return grad_x_view.clone(), grad_w_view.clone()


# ---------------------------------------------------------------------------
# Verification checks
# ---------------------------------------------------------------------------
def check_1_pytorch_cuda() -> str:
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    gpu_count = torch.cuda.device_count()

    torch.manual_seed(42)
    a = torch.randn((512, 512), device=device, dtype=torch.float64)
    b = torch.randn((512, 512), device=device, dtype=torch.float64)
    c_gpu = a @ b
    torch.cuda.synchronize(device)
    c_cpu = a.cpu() @ b.cpu()
    max_err = (c_gpu.cpu() - c_cpu).abs().max().item()
    assert max_err < 1e-10, f"GPU vs CPU matmul mismatch: {max_err}"

    return (
        f"torch={torch.__version__}, cuda={torch.version.cuda}, "
        f"gpus={gpu_count}x {gpu_name}, 512x512 matmul max_err={max_err:.2e}"
    )


def check_2_warp_gpu_jit() -> str:
    wp.init()
    assert wp.is_cuda_available(), "wp.is_cuda_available() is False!"
    cuda_devices = wp.get_cuda_devices()
    assert len(cuda_devices) > 0, "No CUDA devices detected by Warp!"
    dev = wp.get_device("cuda:0")

    n = 4096
    rng = np.random.default_rng(123)
    a_np = rng.uniform(-2.0, 2.0, size=n).astype(np.float32)
    b_np = rng.uniform(-2.0, 2.0, size=n).astype(np.float32)

    a_wp = wp.array(a_np, dtype=float, device=dev)
    b_wp = wp.array(b_np, dtype=float, device=dev)
    out_wp = wp.zeros(n, dtype=float, device=dev)

    wp.launch(kernel=jit_test_kernel, dim=n, inputs=[a_wp, b_wp], outputs=[out_wp], device=dev)
    wp.synchronize_device(dev)

    out_np = out_wp.numpy()
    expected = a_np * a_np + 2.0 * a_np * b_np + np.sin(b_np)
    max_err = float(np.max(np.abs(out_np - expected)))
    assert max_err < 1e-5, f"Warp GPU kernel result mismatch: {max_err}"

    return (
        f"warp={wp.__version__}, device={dev.name} ({dev.alias}), "
        f"n={n}, jit_kernel max_abs_err={max_err:.2e}"
    )


def check_3_torch_warp_autodiff() -> str:
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    n = 16

    # 1) Float64 exact gradient check (analytical vs central finite difference)
    x = torch.randn(n, device=device, dtype=torch.float64, requires_grad=True)
    w = torch.randn(n, device=device, dtype=torch.float64, requires_grad=True)
    c = torch.randn(n, device=device, dtype=torch.float64)

    def eval_loss(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        y = WarpCoupledOp.apply(x_in, w_in)
        return (0.5 * y * y + c * y).sum()

    loss = eval_loss(x, w)
    loss.backward()
    grad_x_ana = x.grad.detach().clone()
    grad_w_ana = w.grad.detach().clone()

    eps = 1e-6
    grad_x_num = torch.zeros_like(grad_x_ana)
    grad_w_num = torch.zeros_like(grad_w_ana)

    with torch.no_grad():
        x_base = x.detach().clone()
        w_base = w.detach().clone()
        for k in range(n):
            xp = x_base.clone()
            xm = x_base.clone()
            xp[k] += eps
            xm[k] -= eps
            grad_x_num[k] = (eval_loss(xp, w_base) - eval_loss(xm, w_base)) / (2.0 * eps)

            wp_t = w_base.clone()
            wm_t = w_base.clone()
            wp_t[k] += eps
            wm_t[k] -= eps
            grad_w_num[k] = (eval_loss(x_base, wp_t) - eval_loss(x_base, wm_t)) / (2.0 * eps)

    floor = torch.tensor(1e-8, device=device, dtype=torch.float64)
    rel_err_x = (
        (grad_x_ana - grad_x_num).abs()
        / torch.maximum(torch.maximum(grad_x_ana.abs(), grad_x_num.abs()), floor)
    ).max().item()
    rel_err_w = (
        (grad_w_ana - grad_w_num).abs()
        / torch.maximum(torch.maximum(grad_w_ana.abs(), grad_w_num.abs()), floor)
    ).max().item()
    max_rel_err = max(rel_err_x, rel_err_w)
    assert max_rel_err < 1e-4, f"Autodiff gradcheck failed: max_rel_err={max_rel_err:.2e} >= 1e-4"

    # 2) Also verify float32 zero-copy forward+backward matches float64 analytical gradients
    x32 = x.detach().to(torch.float32).requires_grad_(True)
    w32 = w.detach().to(torch.float32).requires_grad_(True)
    c32 = c.to(torch.float32)
    y32 = WarpCoupledOp.apply(x32, w32)
    loss32 = (0.5 * y32 * y32 + c32 * y32).sum()
    loss32.backward()
    f32_rel_err = (
        (x32.grad.double() - grad_x_ana).abs()
        / torch.maximum(grad_x_ana.abs(), floor)
    ).max().item()
    assert f32_rel_err < 1e-4, f"FP32 autodiff mismatch vs FP64: {f32_rel_err:.2e}"

    return (
        f"zero-copy verified, max_rel_err(f64 vs FD)={max_rel_err:.2e} "
        f"(dx={rel_err_x:.2e}, dw={rel_err_w:.2e}), f32_vs_f64_rel_err={f32_rel_err:.2e} (< 1e-4)"
    )


def check_4_headless_video_export() -> str:
    assert matplotlib.get_backend().lower() == "agg", f"Unexpected backend: {matplotlib.get_backend()}"

    num_frames = 5
    frames: list[np.ndarray] = []
    xs = np.linspace(0, 2 * np.pi, 200)

    for idx in range(num_frames):
        fig, ax = plt.subplots(figsize=(3.2, 2.4), dpi=100)  # 320x240 (multiple of 16)
        phase = idx * 0.6
        ax.plot(xs, np.sin(xs + phase), lw=2.0, color="#1f77b4", label="field")
        ax.fill_between(xs, 0, np.sin(xs + phase), alpha=0.2, color="#1f77b4")
        ax.set_ylim(-1.2, 1.2)
        ax.set_title(f"Hardware RSI Frame {idx + 1}/{num_frames}")
        ax.grid(True, alpha=0.3)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(rgba[:, :, :3].copy())
        plt.close(fig)

    tmp_dir = Path(tempfile.mkdtemp(prefix="hardware_rsi_vid_"))
    mp4_path = tmp_dir / "test_export.mp4"
    gif_path = tmp_dir / "test_export.gif"

    try:
        with imageio.get_writer(str(mp4_path), fps=5, codec="libx264", macro_block_size=16) as writer:
            for frame in frames:
                writer.append_data(frame)
        imageio.mimsave(str(gif_path), frames, fps=5)

        assert mp4_path.exists() and mp4_path.stat().st_size > 0, "MP4 export failed!"
        assert gif_path.exists() and gif_path.stat().st_size > 0, "GIF export failed!"
        mp4_size = mp4_path.stat().st_size
        gif_size = gif_path.stat().st_size

        mp4_frames = imageio.mimread(str(mp4_path))
        gif_frames = imageio.mimread(str(gif_path))
        assert len(mp4_frames) == num_frames, f"Expected {num_frames} MP4 frames, got {len(mp4_frames)}"
        assert len(gif_frames) == num_frames, f"Expected {num_frames} GIF frames, got {len(gif_frames)}"
    finally:
        for p in (mp4_path, gif_path):
            if p.exists():
                p.unlink()
        if tmp_dir.exists():
            tmp_dir.rmdir()

    assert not mp4_path.exists() and not gif_path.exists(), "Temp video files were not cleaned up!"
    return (
        f"backend={matplotlib.get_backend()}, frames={num_frames}, "
        f"mp4={mp4_size}B, gif={gif_size}B, temp files cleaned"
    )


def main() -> int:
    print("=" * 72)
    print("Hardware RSI Environment Verification")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 72)

    checks = [
        ("1. PyTorch CUDA", check_1_pytorch_cuda),
        ("2. Warp GPU JIT", check_2_warp_gpu_jit),
        ("3. PyTorch <-> Warp Autodiff", check_3_torch_warp_autodiff),
        ("4. Headless Video Export (MP4 + GIF)", check_4_headless_video_export),
    ]

    all_passed = True
    for name, fn in checks:
        try:
            detail = fn()
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:
            all_passed = False
            print(f"[FAIL] {name}: {exc}")
            traceback.print_exc()

    print("=" * 72)
    if all_passed:
        print("SUMMARY: ALL 4 CHECKS PASSED")
        return 0
    print("SUMMARY: SOME CHECKS FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
