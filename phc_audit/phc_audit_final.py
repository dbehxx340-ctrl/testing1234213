#!/usr/bin/env python3
"""Executable audit of the published Polyharmonic Cascade implementation.

The script imports the unmodified upstream ``collective.py`` and runs:

D1. Legacy identity reproduction on fixed-radius directional probes.
D2. ``octaedrum.multi1`` versus dense solves in fp64 and fp32.
D3. Genuine layer tangent contributions using ``Portion``,
    ``Neurocorrelate`` and reverse ``Inaccuracy``.
D4. A genuinely structured O(n*p) radial/contrast quotient solve, compared
    with a dense augmented saddle solve for several radial kernels.
D5. The sign/absolute-residual dual-GN algebra identity.
D6. Demonstration of the published double-mode preparation-buffer dtype bug.

Here n is input dimension and p is the number of right-hand-side columns.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

EXPECTED_COMMIT = "36946cc01496e8ae5264bec20dc90d3f123b0842"
DEFAULT_REPO = Path(os.environ.get("PHC_UPSTREAM", "/home/user/phc/repo"))


def import_upstream(repo: Path):
    repo = repo.resolve()
    if not (repo / "collective.py").is_file():
        raise FileNotFoundError(f"collective.py not found under {repo}")
    sys.path.insert(0, str(repo))
    import collective  # type: ignore
    return collective


def git_commit(repo: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
    except Exception:
        return "unknown"


def stellae_torch(n: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.cat(
        [torch.zeros(1, n, dtype=dtype), -torch.eye(n, dtype=dtype), torch.eye(n, dtype=dtype)],
        dim=0,
    )


def stellae_numpy(n: int) -> np.ndarray:
    return np.concatenate([np.zeros((1, n)), -np.eye(n), np.eye(n)], axis=0)


def fro_rel(a, b, floor: float = 1e-300) -> float:
    if isinstance(a, torch.Tensor):
        return float(torch.linalg.norm(a - b) / max(float(torch.linalg.norm(b)), floor))
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), floor))


# ---------------------------------------------------------------------------
# D1: real upstream legacy identity forward
# ---------------------------------------------------------------------------


def directions_at_radius(n: int, radius: float, batch: int, seed: int) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    out: dict[str, torch.Tensor] = {}

    axis = np.zeros((batch, n)); axis[:, 0] = radius
    out["axis"] = torch.from_numpy(axis)

    diagonal = np.full((batch, n), radius / math.sqrt(n))
    out["diagonal"] = torch.from_numpy(diagonal)

    sparse2 = np.zeros((batch, n))
    k2 = min(2, n)
    for i in range(batch):
        idx = rng.choice(n, size=k2, replace=False)
        sparse2[i, idx] = rng.standard_normal(k2)
    sparse2 *= radius / np.linalg.norm(sparse2, axis=1, keepdims=True)
    out["sparse2"] = torch.from_numpy(sparse2)

    k = max(1, int(round(math.sqrt(n))))
    sparsek = np.zeros((batch, n))
    for i in range(batch):
        idx = rng.choice(n, size=k, replace=False)
        sparsek[i, idx] = rng.standard_normal(k)
    sparsek *= radius / np.linalg.norm(sparsek, axis=1, keepdims=True)
    out["sparse_sqrtn"] = torch.from_numpy(sparsek)

    sphere = rng.standard_normal((batch, n))
    sphere *= radius / np.linalg.norm(sphere, axis=1, keepdims=True)
    out["sphere"] = torch.from_numpy(sphere)
    return out


def test_d1_identity(collective, n_list=(5, 30, 200), radii=(0.5, 1.0, 2.0),
                     batch: int = 128, seed: int = 42, b: float = 5.0,
                     c: float = 400.0) -> list[dict]:
    rows: list[dict] = []
    for n in n_list:
        invmode = (2 * n + 1) > 250  # actual Collective branch rule
        layer = collective.ApproxLayer(b, c, n, n, 1, invmode)
        for radius in radii:
            for name, x in directions_at_radius(n, radius, batch, seed).items():
                x = x.to(torch.float64)
                # Use the actual upstream inference method.
                y = layer.CalcIgnis(x.unsqueeze(0)).squeeze(0)
                rel = torch.linalg.vector_norm(y - x, dim=-1) / torch.linalg.vector_norm(x, dim=-1)
                rows.append({
                    "n": n, "radius": radius, "direction": name,
                    "branch": "structured" if invmode else "dense",
                    "samples": batch,
                    "rel_median": float(rel.median()),
                    "rel_mean": float(rel.mean()),
                    "rel_max": float(rel.max()),
                })
    return rows


# ---------------------------------------------------------------------------
# D2: structured finite-(b,c) inverse parity
# ---------------------------------------------------------------------------


def build_kcc_torch(n: int, b: float, c: float, dtype: torch.dtype) -> torch.Tensor:
    centers = stellae_torch(n, dtype).unsqueeze(0)
    h2 = (centers * centers).sum(dim=-1, keepdim=True)
    base = (h2 + 1).repeat(1, 1, n)
    md = torch.cat([h2, base + 2 * centers, base - 2 * centers], dim=-1)
    N = 2 * n + 1
    md = md + torch.eye(N, dtype=dtype)
    K = 0.5 * md * (torch.log(md) - 2 * b) + c
    K = K + b * torch.eye(N, dtype=dtype)
    return K.squeeze(0)


def kernel_xc_torch(x: torch.Tensor, b: float, c: float) -> torch.Tensor:
    centers = stellae_torch(x.shape[1], x.dtype)
    m = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(dim=-1).clamp_min(1e-10)
    return 0.5 * m * (torch.log(m) - 2 * b) + c


def apply_structured_inverse(collective, n: int, b: float, c: float,
                             y: torch.Tensor) -> torch.Tensor:
    # Upstream expects shape (outs, 2n+1, p).
    return collective.octaedrum(b, c, n).multi1(y.unsqueeze(0)).squeeze(0)


def parity_metrics(K: torch.Tensor, y: torch.Tensor, u: torch.Tensor,
                   u_ref: torch.Tensor, kxc: torch.Tensor) -> dict:
    f = kxc @ u
    f_ref = kxc @ u_ref
    return {
        "coef_vs_ref": fro_rel(u, u_ref),
        "residual": fro_rel(K @ u, y),
        "forward_vs_ref": fro_rel(f, f_ref),
    }


def test_d2_structured_parity(collective, n_list=(125, 200, 400, 784),
                              rhs: int = 8, seed: int = 0,
                              b: float = 5.0, c: float = 400.0) -> list[dict]:
    torch.manual_seed(seed)
    rows: list[dict] = []
    for n in n_list:
        N = 2 * n + 1
        y64 = torch.randn(N, rhs, dtype=torch.float64)
        x64 = torch.randn(64, n, dtype=torch.float64) * 0.5
        K64 = build_kcc_torch(n, b, c, torch.float64)
        kxc64 = kernel_xc_torch(x64, b, c)

        t0 = time.perf_counter()
        ref64 = torch.linalg.solve(K64, y64)
        dense64_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        struct64 = apply_structured_inverse(collective, n, b, c, y64)
        struct64_s = time.perf_counter() - t0
        m64 = parity_metrics(K64, y64, struct64, ref64, kxc64)
        m64["dense_residual"] = fro_rel(K64 @ ref64, y64)

        K32 = K64.float(); y32 = y64.float(); x32 = x64.float()
        kxc32 = kernel_xc_torch(x32, b, c)
        t0 = time.perf_counter()
        dense32 = torch.linalg.solve(K32, y32)
        dense32_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        struct32 = apply_structured_inverse(collective, n, b, c, y32)
        struct32_s = time.perf_counter() - t0

        # Same-dtype structured/dense parity and both against fp64 reference.
        row = {
            "n": n, "N": N, "rhs": rhs,
            "fp64": m64,
            "fp32": {
                "struct_vs_dense32": fro_rel(struct32, dense32),
                "struct_vs_ref64": fro_rel(struct32.double(), ref64),
                "dense_vs_ref64": fro_rel(dense32.double(), ref64),
                "struct_residual32": fro_rel(K32 @ struct32, y32),
                "dense_residual32": fro_rel(K32 @ dense32, y32),
                "struct_forward_vs_ref64": fro_rel(
                    (kxc32 @ struct32).double(), kxc64 @ ref64
                ),
                "dense_forward_vs_ref64": fro_rel(
                    (kxc32 @ dense32).double(), kxc64 @ ref64
                ),
            },
            "seconds": {
                "dense64": dense64_s, "struct64": struct64_s,
                "dense32": dense32_s, "struct32": struct32_s,
            },
        }
        rows.append(row)
        # Release the largest matrices before the next n.
        del K64, K32, ref64, dense32, struct64, struct32
    return rows


# ---------------------------------------------------------------------------
# D3: genuine tangent contributions for a fixed-linear-readout stack
# ---------------------------------------------------------------------------


def build_identity_stack(collective, q: int, n: int, b: float, c: float):
    invmode = (2 * n + 1) > 250
    return [collective.ApproxLayer(b, c, n, n, 1, invmode) for _ in range(q)]


def stack_forward(layers, x: torch.Tensor):
    tx = x.unsqueeze(0)
    acts = [tx]
    for layer in layers:
        tx = layer.Portion(tx)
        acts.append(tx)
    return acts


def true_omegas(layers, acts, readout: torch.Tensor):
    G = readout.expand(1, acts[-1].shape[1], -1).clone()
    omegas = [None] * len(layers)
    for ell in reversed(range(len(layers))):
        omegas[ell] = layers[ell].Neurocorrelate(G).squeeze(0)
        G = layers[ell].Inaccuracy(G)
    return omegas


def matrix_alignment(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a * b).sum() / (torch.linalg.norm(a) * torch.linalg.norm(b)))


def residual_filter(W: torch.Tensor, alpha: float) -> torch.Tensor:
    B = W.shape[0]
    I = torch.eye(B, dtype=W.dtype)
    return alpha * torch.linalg.solve(W + alpha * I, I)


def best_filter_alpha(W: torch.Tensor, O1: torch.Tensor, q: int) -> dict:
    evals = torch.linalg.eigvalsh(0.5 * (O1 + O1.T))
    positive = evals[evals > max(float(evals.max()), 1.0) * 1e-12]
    alpha1 = float(positive.median()) if positive.numel() else max(float(torch.trace(O1) / O1.shape[0]), 1e-12)
    target = residual_filter(O1, alpha1)

    # Search around the naive alpha_q = q*alpha1 over four decades.
    ratios = torch.logspace(-2, 2, 241, dtype=torch.float64)
    best = (float("inf"), None, None)
    for ratio in ratios:
        alpha = float(ratio) * q * alpha1
        filt = residual_filter(W, alpha)
        err = fro_rel(filt, target)
        if err < best[0]:
            best = (err, alpha, float(ratio))
    return {
        "alpha1": alpha1,
        "alpha_star": best[1],
        "alpha_star_over_qalpha1": best[2],
        "filter_mismatch": best[0],
    }


def stack_scalar_output(layers, x: torch.Tensor, readout: torch.Tensor) -> torch.Tensor:
    tx = x.unsqueeze(0)
    for layer in layers:
        tx = layer.CalcIgnis(tx)
    return (tx.squeeze(0) * readout.reshape(1, -1)).sum(dim=-1)


def test_d3_finite_difference(collective, n: int = 2, q: int = 2,
                              batch: int = 4, seed: int = 123,
                              eps: float = 1e-6, b: float = 5.0,
                              c: float = 400.0) -> dict:
    """Check sum(Omega_l) against a finite-difference parameter Jacobian."""
    torch.manual_seed(seed)
    layers = build_identity_stack(collective, q, n, b, c)
    x = torch.randn(batch, n, dtype=torch.float64) * 0.3
    rng = np.random.default_rng(seed)
    a_np = rng.standard_normal(n); a_np /= np.linalg.norm(a_np)
    readout = torch.from_numpy(a_np).view(1, 1, n)

    acts = stack_forward(layers, x)
    omegas = true_omegas(layers, acts, readout)
    W_analytic = sum(omegas)

    columns = []
    for layer in layers:
        flat = layer.rez.view(-1)
        for j in range(flat.numel()):
            original = float(flat[j])
            flat[j] = original + eps; layer.Turbine()
            plus = stack_scalar_output(layers, x, readout)
            flat[j] = original - eps; layer.Turbine()
            minus = stack_scalar_output(layers, x, readout)
            flat[j] = original; layer.Turbine()
            columns.append(((plus - minus) / (2 * eps)).detach().clone())
    J_fd = torch.stack(columns, dim=1)
    W_fd = J_fd @ J_fd.T
    return {
        "n": n, "q": q, "batch": batch, "parameters": J_fd.shape[1],
        "finite_difference_step": eps,
        "W_relative_error": fro_rel(W_analytic, W_fd),
        "W_max_abs_error": float(torch.max(torch.abs(W_analytic - W_fd))),
    }


def test_d3_tangent(collective, n_list=(3, 10, 30), q_list=(3, 5, 10, 20),
                    batch: int = 32, seed: int = 0,
                    b: float = 5.0, c: float = 400.0) -> list[dict]:
    rows: list[dict] = []
    for n in n_list:
        for q in q_list:
            torch.manual_seed(seed)
            layers = build_identity_stack(collective, q, n, b, c)
            x = torch.randn(batch, n, dtype=torch.float64)
            acts = stack_forward(layers, x)
            rng = np.random.default_rng(seed + n)
            a = rng.standard_normal(n); a /= np.linalg.norm(a)
            readout = torch.from_numpy(a).view(1, 1, n)
            omegas = true_omegas(layers, acts, readout)
            W = sum(omegas)
            norms = torch.tensor([torch.linalg.norm(o) for o in omegas])
            scales = norms / norms[0]
            O1 = omegas[0]
            gamma = float((W * O1).sum() / (O1 * O1).sum())
            aligns = [
                matrix_alignment(omegas[i], omegas[j])
                for i in range(q) for j in range(i + 1, q)
            ]
            spec = torch.linalg.eigvalsh(0.5 * (W + W.T))
            pos = spec[spec > max(float(spec.max()), 1.0) * 1e-12]
            filt = best_filter_alpha(W, O1, q)
            norm_W = max(float(torch.linalg.norm(W)), 1e-300)
            rows.append({
                "n": n, "q": q, "batch": batch,
                "model": "legacy square stack + fixed random unit linear readout",
                "scale_min": float(scales.min()),
                "scale_max": float(scales.max()),
                "scale_mean": float(scales.mean()),
                "eps_best_scalar": float(torch.linalg.norm(W - gamma * O1)) / norm_W,
                "eps_qOmega1": float(torch.linalg.norm(W - q * O1)) / norm_W,
                "gamma_over_q": gamma / q,
                "alignment_min": min(aligns),
                "alignment_mean": float(np.mean(aligns)),
                "alignment_first_last": matrix_alignment(omegas[0], omegas[-1]),
                "W_rank_numeric": int(pos.numel()),
                "W_eig_max": float(spec.max()),
                "W_eig_min_positive": float(pos.min()) if pos.numel() else 0.0,
                **filt,
            })
    return rows


# ---------------------------------------------------------------------------
# D4: structured O(n*p) quotient center solve
# ---------------------------------------------------------------------------

Kernel = Callable[[np.ndarray], np.ndarray]


def kernel_values(phi: Kernel) -> tuple[float, float, float, float]:
    points = np.array([0.0, 1.0, math.sqrt(2.0), 2.0])
    vals = np.asarray(phi(points), dtype=float)
    return tuple(float(v) for v in vals)  # type: ignore


def mode_eigenvalues(n: int, phi: Kernel) -> tuple[float, float]:
    a0, a1, a2, a4 = kernel_values(phi)
    lam_c = a0 + a4 - 2 * a2
    lam_r = a0 + (a4 + 2 * (n - 1) * a2 - 4 * n * a1) / (2 * n + 1)
    return lam_c, lam_r


def project_affine_nodal(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (Pi_P y, affine coefficients) for nodes [0,-I,+I]."""
    N, p = y.shape
    n = (N - 1) // 2
    y0, ym, yp = y[0:1], y[1:n + 1], y[n + 1:]
    const = (y0 + ym.sum(axis=0, keepdims=True) + yp.sum(axis=0, keepdims=True)) / N
    linear = 0.5 * (yp - ym)
    projected = np.concatenate([const, const - linear, const + linear], axis=0)
    A = np.concatenate([const, linear], axis=0)
    return projected, A


def project_radial(y: np.ndarray) -> np.ndarray:
    N = y.shape[0]; n = (N - 1) // 2
    r = np.concatenate([np.array([-2.0 * n]), np.ones(2 * n)])
    r /= np.linalg.norm(r)
    return r[:, None] @ (r[None, :] @ y)


def apply_center_kernel_structured(z: np.ndarray, phi: Kernel) -> np.ndarray:
    """Apply K(C,C) to z in O(n*p), nodes ordered [0,-I,+I]."""
    N, p = z.shape; n = (N - 1) // 2
    a0, a1, a2, a4 = kernel_values(phi)
    z0, zm, zp = z[0:1], z[1:n + 1], z[n + 1:]
    shell_sum = zm.sum(axis=0, keepdims=True) + zp.sum(axis=0, keepdims=True)
    out0 = a0 * z0 + a1 * shell_sum
    base = a1 * z0 + a2 * shell_sum
    outm = base + (a0 - a2) * zm + (a4 - a2) * zp
    outp = base + (a4 - a2) * zm + (a0 - a2) * zp
    return np.concatenate([out0, outm, outp], axis=0)


def fast_two_mode_solve(n: int, y: np.ndarray, phi: Kernel) -> tuple[np.ndarray, np.ndarray, float, float]:
    """O(n*p) center solve, without dense Q, K, SVD, QR or eigendecomposition."""
    lam_c, lam_r = mode_eigenvalues(n, phi)
    scale = max(abs(v) for v in kernel_values(phi))
    tol = 100 * np.finfo(float).eps * max(scale, 1.0)
    if abs(lam_c) <= tol or abs(lam_r) <= tol:
        raise np.linalg.LinAlgError(
            f"singular quotient modes: lambda_c={lam_c:.3e}, lambda_r={lam_r:.3e}"
        )
    yP, _ = project_affine_nodal(y)
    yr = project_radial(y)
    yc = y - yP - yr
    z = yc / lam_c + yr / lam_r
    residual = y - apply_center_kernel_structured(z, phi)
    _, A = project_affine_nodal(residual)
    return z, A, lam_c, lam_r


def dense_saddle_solve(n: int, y: np.ndarray, phi: Kernel) -> tuple[np.ndarray, np.ndarray]:
    C = stellae_numpy(n); N = 2 * n + 1
    P = np.concatenate([np.ones((N, 1)), C], axis=1)
    distances = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
    K = phi(distances)
    M = np.block([[K, P], [P.T, np.zeros((n + 1, n + 1))]])
    rhs = np.concatenate([y, np.zeros((n + 1, y.shape[1]))], axis=0)
    sol = np.linalg.solve(M, rhs)
    return sol[:N], sol[N:]


def apply_za(x: np.ndarray, z: np.ndarray, A: np.ndarray, phi: Kernel) -> np.ndarray:
    n = x.shape[1]; C = stellae_numpy(n)
    P = np.concatenate([np.ones((x.shape[0], 1)), x], axis=1)
    distances = np.linalg.norm(x[:, None, :] - C[None, :, :], axis=-1)
    return P @ A + phi(distances) @ z


def kernels() -> dict[str, Kernel]:
    return {
        "r2_log_r": lambda r: np.where(r > 0, r * r * np.log(np.clip(r, 1e-300, None)), 0.0),
        "r3": lambda r: r ** 3,
        "gaussian_l1": lambda r: np.exp(-(r ** 2)),
        "gaussian_l20_near_singular": lambda r: np.exp(-((r / 20.0) ** 2)),
        "matern32_l1": lambda r: (1 + math.sqrt(3) * r) * np.exp(-math.sqrt(3) * r),
        "inverse_multiquadric": lambda r: 1.0 / np.sqrt(1.0 + r * r),
    }


def test_d4_two_mode(n_list=(5, 10, 30), rhs: int = 4, batch: int = 32,
                     seed: int = 1) -> tuple[list[dict], dict]:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for name, phi in kernels().items():
        for n in n_list:
            y = rng.standard_normal((2 * n + 1, rhs))
            zf, Af, lc, lr = fast_two_mode_solve(n, y, phi)
            zd, Ad = dense_saddle_solve(n, y, phi)
            C = stellae_numpy(n)
            x = rng.standard_normal((batch, n))
            ff_nodes = apply_za(C, zf, Af, phi)
            ff = apply_za(x, zf, Af, phi)
            fd = apply_za(x, zd, Ad, phi)
            rows.append({
                "kernel": name, "n": n, "rhs": rhs,
                "lambda_contrast": lc, "lambda_radial": lr,
                "nodes_reproduction": fro_rel(ff_nodes, y),
                "offnode_vs_dense": fro_rel(ff, fd),
                "coef_z_vs_dense": fro_rel(zf, zd),
                "coef_A_vs_dense": fro_rel(Af, Ad),
            })
    singular_ok = False; singular_message = ""
    try:
        y = rng.standard_normal((11, rhs))
        fast_two_mode_solve(5, y, lambda r: np.ones_like(r))
    except np.linalg.LinAlgError as exc:
        singular_ok = True; singular_message = str(exc)
    return rows, {"constant_kernel_rejected": singular_ok, "message": singular_message}


# ---------------------------------------------------------------------------
# D5: sign/absolute dual-GN identity
# ---------------------------------------------------------------------------


def test_d5_sign_gn(seed: int = 7, batch: int = 17, params: int = 41,
                    alpha: float = 0.3) -> dict:
    rng = np.random.default_rng(seed)
    J = rng.standard_normal((batch, params))
    r = rng.standard_normal((batch, 1))
    D = np.diag(np.where(r[:, 0] < 0, -1.0, 1.0))
    abs_r = np.abs(r)
    W = J @ J.T
    delta_direct = J.T @ np.linalg.solve(W + alpha * np.eye(batch), r)
    J_tilde = D @ J
    q = np.linalg.solve(J_tilde @ J_tilde.T + alpha * np.eye(batch), abs_r)
    delta_sign = J_tilde.T @ q
    return {"relative_delta_error": fro_rel(delta_sign, delta_direct)}


# ---------------------------------------------------------------------------
# D6: published dtype-buffer behavior
# ---------------------------------------------------------------------------


def test_d6_dtype_buffer(collective) -> dict:
    # The published scripts do not call torch.set_default_dtype(float64).
    # Reproduce that normal PyTorch state explicitly, then restore our audit
    # default so this test cannot affect later callers.
    previous_default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        layer = collective.ApproxLayer(5.0, 400.0, 3, 3, 1, False)
        x = torch.randn(7, 3, dtype=torch.float64)
        direct = layer.Preparation(x)
        prepared = layer.PreparationPars(x)
        result = {
            "torch_default_dtype_during_test": str(torch.get_default_dtype()),
            "input_dtype": str(x.dtype),
            "Preparation_direct_dtype": str(direct.dtype),
            "PreparationPars_buffer_dtype": str(prepared.dtype),
            "downcast_observed": prepared.dtype != x.dtype,
        }
        try:
            _ = layer.Portion1(prepared)
            result["mixed_matmul"] = "succeeded"
        except Exception as exc:
            result["mixed_matmul"] = f"failed: {type(exc).__name__}: {exc}"
        return result
    finally:
        torch.set_default_dtype(previous_default)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def print_summary(results: dict) -> None:
    print("=" * 96)
    print("PHC executable audit — final")
    print("=" * 96)
    print(json.dumps(results["metadata"], ensure_ascii=False, indent=2))

    print("\n[D1] Legacy identity, selected rows")
    print(f"{'n':>5} {'r':>5} {'direction':>14} {'branch':>11} {'median':>11} {'max':>11}")
    for row in results["D1_identity"]:
        if row["direction"] in {"axis", "diagonal", "sphere"}:
            print(f"{row['n']:5d} {row['radius']:5.1f} {row['direction']:>14} {row['branch']:>11}"
                  f" {row['rel_median']:11.4e} {row['rel_max']:11.4e}")

    print("\n[D2] Structured finite solver parity")
    print(f"{'n':>5} {'fp64 coef':>12} {'fp64 res':>12} {'fp32 S-vs-ref':>15}"
          f" {'fp32 D-vs-ref':>15} {'fp32 S res':>13}")
    for row in results["D2_structured"]:
        print(f"{row['n']:5d} {row['fp64']['coef_vs_ref']:12.3e} {row['fp64']['residual']:12.3e}"
              f" {row['fp32']['struct_vs_ref64']:15.3e} {row['fp32']['dense_vs_ref64']:15.3e}"
              f" {row['fp32']['struct_residual32']:13.3e}")

    print("\n[D3] Genuine tangent contributions for fixed-linear-readout stack")
    print("finite-difference W check:", results["D3_finite_difference"])
    print(f"{'n':>4} {'q':>4} {'min al.':>9} {'mean al.':>9} {'eps qO':>10} {'gam/q':>8}"
          f" {'a*/qa1':>9} {'filter err':>11}")
    for row in results["D3_tangent"]:
        print(f"{row['n']:4d} {row['q']:4d} {row['alignment_min']:9.4f} {row['alignment_mean']:9.4f}"
              f" {row['eps_qOmega1']:10.3e} {row['gamma_over_q']:8.3f}"
              f" {row['alpha_star_over_qalpha1']:9.3f} {row['filter_mismatch']:11.3e}")

    print("\n[D4] O(n*p) two-mode solver versus dense saddle")
    print(f"{'kernel':>28} {'n':>4} {'lam_c':>11} {'lam_r':>11} {'nodes':>11} {'offnode':>11}")
    for row in results["D4_two_mode"]:
        print(f"{row['kernel']:>28} {row['n']:4d} {row['lambda_contrast']:11.3e}"
              f" {row['lambda_radial']:11.3e} {row['nodes_reproduction']:11.3e}"
              f" {row['offnode_vs_dense']:11.3e}")
    print("constant-kernel singularity guard:", results["D4_singularity_guard"])

    print("\n[D5] sign/abs GN delta relative error:", results["D5_sign_gn"]["relative_delta_error"])
    print("[D6] dtype buffer:", results["D6_dtype"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results_final.json"))
    args = parser.parse_args()

    repo = args.repo.resolve()
    collective = import_upstream(repo)
    commit = git_commit(repo)
    if commit != EXPECTED_COMMIT:
        print(f"WARNING: expected commit {EXPECTED_COMMIT}, got {commit}", file=sys.stderr)

    torch.set_default_dtype(torch.float64)
    results = {
        "metadata": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "upstream_repo": str(repo),
            "upstream_commit": commit,
            "collective_py": str(Path(collective.__file__).resolve()),
            "default_dtype": str(torch.get_default_dtype()),
        }
    }
    results["D1_identity"] = test_d1_identity(collective)
    results["D2_structured"] = test_d2_structured_parity(collective)
    results["D3_finite_difference"] = test_d3_finite_difference(collective)
    results["D3_tangent"] = test_d3_tangent(collective)
    d4, guard = test_d4_two_mode()
    results["D4_two_mode"] = d4
    results["D4_singularity_guard"] = guard
    results["D5_sign_gn"] = test_d5_sign_gn()
    results["D6_dtype"] = test_d6_dtype_buffer(collective)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(results)
    print(f"\nJSON written to {args.output}")


if __name__ == "__main__":
    main()
