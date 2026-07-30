#!/usr/bin/env python3
"""Additional theory-oriented executable checks for PHC.

These checks target identities and structural consequences that can be tested
without training benchmark datasets. The unmodified upstream collective.py is
used wherever the claim concerns the published implementation.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phc_audit_final as base  # noqa: E402


def flatten_rez(model) -> torch.Tensor:
    return torch.cat([layer.rez.reshape(-1) for layer in model.lev])


def randomize_model_rez(model, seed: int = 0, scale: float = 0.15) -> None:
    torch.manual_seed(seed)
    for layer in model.lev:
        layer.rez = torch.randn_like(layer.rez) * scale
        layer.Turbine()


def finite_difference_model_jacobian(model, H: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Jacobian of scalar model outputs for each sample w.r.t. all nodal values."""
    columns = []
    for layer in model.lev:
        flat = layer.rez.reshape(-1)
        for j in range(flat.numel()):
            old = float(flat[j])
            flat[j] = old + eps; layer.Turbine()
            plus = model.CalcPure(H).reshape(-1)
            flat[j] = old - eps; layer.Turbine()
            minus = model.CalcPure(H).reshape(-1)
            flat[j] = old; layer.Turbine()
            columns.append(((plus - minus) / (2 * eps)).clone())
    return torch.stack(columns, dim=1)


def analytic_model_jacobian(model, H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Khatri-Rao Jacobian assembled from upstream H and reverse G."""
    value = model.lev[0].Portion1(H)
    for layer in model.lev[1:]:
        value = layer.Portion(value)
    G = torch.ones_like(value)  # scalar output derivative
    blocks = [None] * len(model.lev)
    for ell in reversed(range(len(model.lev))):
        Hl = model.lev[ell].H
        # outs=1 here; parameter flattening is node-major then output-major.
        blocks[ell] = torch.einsum("sbi,sbo->sbio", Hl, G).reshape(Hl.shape[1], -1)
        if ell > 0:
            G = model.lev[ell].Inaccuracy(G)
    return value, torch.cat(blocks, dim=1)


# ---------------------------------------------------------------------------
# T1: actual Collective.Obuchenie versus explicit damped GN
# ---------------------------------------------------------------------------


def test_t1_actual_gn(collective, seed: int = 11, alpha: float = 0.7,
                      eps: float = 1e-6) -> dict:
    torch.manual_seed(seed)
    model = collective.Collective([2, 2, 1], "double", "cpu", "regression")
    randomize_model_rez(model, seed=seed, scale=0.2)
    x = torch.randn(4, 2, dtype=torch.float64) * 0.25
    H = model.lev[0].Preparation(x.unsqueeze(0))
    pred, J = analytic_model_jacobian(model, H)
    target = pred + torch.tensor([[[0.4], [-0.7], [0.2], [0.9]]], dtype=torch.float64)
    J_fd = finite_difference_model_jacobian(model, H, eps)
    r = (target - pred).reshape(-1, 1)
    delta_explicit = J.T @ torch.linalg.solve(J @ J.T + alpha * torch.eye(J.shape[0]), r)

    before = flatten_rez(model).clone()
    model.Obuchenie(H, target, alpha)
    delta_code = (flatten_rez(model) - before).reshape(-1, 1)
    return {
        "schema": [2, 2, 1], "batch": 4, "parameters": J.shape[1],
        "finite_difference_step": eps,
        "jacobian_vs_finite_difference": base.fro_rel(J, J_fd),
        "relative_update_error": base.fro_rel(delta_code, delta_explicit),
        "max_abs_update_error": float(torch.max(torch.abs(delta_code - delta_explicit))),
    }


# ---------------------------------------------------------------------------
# T2: staged trainability caused by zero final package
# ---------------------------------------------------------------------------


def layer_delta_norms(before: list[torch.Tensor], model) -> list[float]:
    return [float(torch.linalg.norm(layer.rez - old)) for old, layer in zip(before, model.lev)]


def test_t2_first_batch_staging(collective, seed: int = 12, alpha: float = 5.0) -> dict:
    torch.manual_seed(seed)
    model = collective.Collective([3, 3, 3, 1], "double", "cpu", "regression")
    x = torch.randn(6, 3, dtype=torch.float64) * 0.2
    H = model.lev[0].Preparation(x.unsqueeze(0))
    target = torch.randn(1, 6, 1, dtype=torch.float64)

    initial_final_norm = float(torch.linalg.norm(model.lev[-1].kof))
    before1 = [layer.rez.clone() for layer in model.lev]
    model.Obuchenie(H, target, alpha)
    delta1 = layer_delta_norms(before1, model)

    before2 = [layer.rez.clone() for layer in model.lev]
    model.Obuchenie(H, target, alpha)
    delta2 = layer_delta_norms(before2, model)
    return {
        "schema": [3, 3, 3, 1],
        "initial_final_coefficient_norm": initial_final_norm,
        "first_batch_layer_update_norms": delta1,
        "second_batch_layer_update_norms": delta2,
        "first_batch_only_final_nonzero": all(v == 0.0 for v in delta1[:-1]) and delta1[-1] > 0,
        "second_batch_reaches_earlier_layers": any(v > 0 for v in delta2[:-1]),
    }


# ---------------------------------------------------------------------------
# T3: input derivative and clamp consistency
# ---------------------------------------------------------------------------


def finite_difference_input(layer, x: torch.Tensor, gr: torch.Tensor, eps: float) -> torch.Tensor:
    n = x.shape[-1]
    out = torch.zeros_like(x)
    for j in range(n):
        xp = x.clone(); xm = x.clone()
        xp[..., j] += eps; xm[..., j] -= eps
        fp = layer.CalcIgnis(xp)
        fm = layer.CalcIgnis(xm)
        out[..., j] = (((fp - fm) * gr).sum(dim=-1) / (2 * eps))
    return out


def test_t3_derivatives(collective, seed: int = 13) -> dict:
    torch.manual_seed(seed)
    layer = collective.ApproxLayer(5.0, 400.0, 3, 3, 1, False)
    layer.rez = torch.randn_like(layer.rez) * 0.1
    layer.Turbine()
    x = torch.tensor([[[0.23, -0.17, 0.31]]], dtype=torch.float64)
    gr = torch.randn(1, 1, 3, dtype=torch.float64)
    layer.Portion(x)
    analytic = layer.Inaccuracy(gr)
    fd = finite_difference_input(layer, x, gr, 1e-6)

    # Isolate the center kernel coefficient. Inside the clamp radius the
    # forward is constant, but Inaccuracy differentiates the unclamped formula.
    clamp_layer = collective.ApproxLayer(5.0, 400.0, 3, 3, 1, False)
    clamp_layer.kof.zero_(); clamp_layer.kof[0, 0, 0] = 1.0
    clamp_gr = torch.zeros(1, 1, 3, dtype=torch.float64); clamp_gr[0, 0, 0] = 1.0

    def clamp_case(delta: float, fd_eps: float) -> dict:
        xc = torch.tensor([[[delta, 0.0, 0.0]]], dtype=torch.float64)
        clamp_layer.Portion(xc)
        an = clamp_layer.Inaccuracy(clamp_gr)
        num = finite_difference_input(clamp_layer, xc, clamp_gr, fd_eps)
        return {
            "delta": delta, "squared_distance": delta * delta,
            "analytic_dx0": float(an[0, 0, 0]),
            "finite_difference_dx0": float(num[0, 0, 0]),
            "absolute_mismatch": float(abs(an[0, 0, 0] - num[0, 0, 0])),
        }

    return {
        "away_from_clamp_relative_error": base.fro_rel(analytic, fd),
        "away_from_clamp_max_abs_error": float(torch.max(torch.abs(analytic - fd))),
        "inside_clamp": clamp_case(1e-6, 1e-7),
        "outside_clamp": clamp_case(2e-5, 1e-7),
        "clamp_squared_distance_threshold": 1e-10,
    }


# ---------------------------------------------------------------------------
# T4: analytic full finite-(b,c) spectrum and SPD conditions
# ---------------------------------------------------------------------------


def predicted_full_spectrum(n: int, b: float, c: float) -> np.ndarray:
    L = math.log(2.0)
    odd = 4.0 * (b - L)
    contrast = 2.0 * L
    B = np.array([
        [c, math.sqrt(2 * n) * (c - b)],
        [math.sqrt(2 * n) * (c - b), 2 * n * c - 4 * n * b + 2 * (n + 1) * L],
    ])
    return np.sort(np.concatenate([
        np.full(n, odd), np.full(max(n - 1, 0), contrast), np.linalg.eigvalsh(B)
    ]))


def finite_spd_condition(n: int, b: float, c: float) -> bool:
    L = math.log(2.0)
    return b > L and c > n * b * b / ((n + 1) * L)


def test_t4_finite_spectrum() -> list[dict]:
    cases = [
        (3, 5.0, 400.0), (10, 5.0, 400.0), (30, 10.0, 1000.0),
        (30, 30.0, 1000.0), (10, 0.5, 400.0),
    ]
    rows = []
    for n, b, c in cases:
        K = base.build_kcc_torch(n, b, c, torch.float64).numpy()
        measured = np.linalg.eigvalsh(K)
        predicted = predicted_full_spectrum(n, b, c)
        rows.append({
            "n": n, "b": b, "c": c,
            "max_abs_spectrum_error": float(np.max(np.abs(measured - predicted))),
            "min_eigenvalue": float(measured[0]),
            "negative_eigenvalues": int(np.sum(measured < -1e-10)),
            "predicted_SPD": finite_spd_condition(n, b, c),
            "measured_SPD": bool(measured[0] > 0),
        })
    return rows


# ---------------------------------------------------------------------------
# T5: augmented interpolant is exactly gauge-invariant off-node
# ---------------------------------------------------------------------------


def tps_phi(r: np.ndarray) -> np.ndarray:
    return np.where(r > 0, r * r * np.log(np.clip(r, 1e-300, None)), 0.0)


def augmented_solve_centers(C: np.ndarray, y: np.ndarray, b: float, c: float):
    N, d = C.shape
    P = np.concatenate([np.ones((N, 1)), C], axis=1)
    dist = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
    D = dist ** 2
    K = tps_phi(dist) - b * D + c * np.ones((N, N))
    M = np.block([[K, P], [P.T, np.zeros((d + 1, d + 1))]])
    rhs = np.concatenate([y, np.zeros((d + 1, y.shape[1]))], axis=0)
    sol = np.linalg.solve(M, rhs)
    return sol[:N], sol[N:]


def augmented_apply(x: np.ndarray, C: np.ndarray, lam: np.ndarray,
                    beta: np.ndarray, b: float, c: float) -> np.ndarray:
    dist = np.linalg.norm(x[:, None, :] - C[None, :, :], axis=-1)
    k = tps_phi(dist) - b * dist ** 2 + c
    P = np.concatenate([np.ones((len(x), 1)), x], axis=1)
    return k @ lam + P @ beta


def test_t5_gauge_invariance(seed: int = 14) -> list[dict]:
    rng = np.random.default_rng(seed)
    C = rng.standard_normal((10, 3))
    y = rng.standard_normal((10, 2))
    x = rng.standard_normal((25, 3))
    lam0, beta0 = augmented_solve_centers(C, y, 0.0, 0.0)
    f0 = augmented_apply(x, C, lam0, beta0, 0.0, 0.0)
    rows = []
    for b, c in [(5.0, 400.0), (10.0, 1000.0), (7.33054, 1e6)]:
        lam, beta = augmented_solve_centers(C, y, b, c)
        f = augmented_apply(x, C, lam, beta, b, c)
        rows.append({
            "b": b, "c": c,
            "lambda_vs_pure": base.fro_rel(lam, lam0),
            "offnode_vs_pure": base.fro_rel(f, f0),
            "constraint_residual": float(np.linalg.norm(
                np.concatenate([np.ones((len(C), 1)), C], axis=1).T @ lam
            )),
            "beta_shift_norm": float(np.linalg.norm(beta - beta0)),
        })
    return rows


# ---------------------------------------------------------------------------
# T6: exact B_n equivariance, but not arbitrary O(n) equivariance
# ---------------------------------------------------------------------------


def test_t6_equivariance(collective, n: int = 7, batch: int = 20, seed: int = 15) -> dict:
    rng = np.random.default_rng(seed)
    layer = collective.ApproxLayer(5.0, 400.0, n, n, 1, False)
    x = torch.from_numpy(rng.standard_normal((batch, n)) * 0.4).double()

    perm = rng.permutation(n)
    signs = rng.choice([-1.0, 1.0], size=n)
    G = np.zeros((n, n)); G[np.arange(n), perm] = signs
    Gt = torch.from_numpy(G).double()
    fx = layer.CalcIgnis(x.unsqueeze(0)).squeeze(0)
    fgx = layer.CalcIgnis((x @ Gt.T).unsqueeze(0)).squeeze(0)
    signed_perm_err = base.fro_rel(fgx, fx @ Gt.T)

    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Qt = torch.from_numpy(Q).double()
    fqx = layer.CalcIgnis((x @ Qt.T).unsqueeze(0)).squeeze(0)
    arbitrary_rotation_err = base.fro_rel(fqx, fx @ Qt.T)
    return {
        "n": n, "signed_permutation_equivariance_error": signed_perm_err,
        "arbitrary_rotation_equivariance_error": arbitrary_rotation_err,
    }


# ---------------------------------------------------------------------------
# T7: structured multi2 (right inverse action) parity
# ---------------------------------------------------------------------------


def test_t7_multi2(collective, n_list=(125, 200, 784), batch: int = 8,
                   seed: int = 16, b: float = 5.0, c: float = 400.0) -> list[dict]:
    torch.manual_seed(seed)
    rows = []
    for n in n_list:
        N = 2 * n + 1
        K64 = base.build_kcc_torch(n, b, c, torch.float64)
        H64 = torch.randn(1, batch, N, dtype=torch.float64)
        ref64 = torch.linalg.solve(K64, H64.squeeze(0).T).T.unsqueeze(0)
        got64 = collective.octaedrum(b, c, n).multi2(H64)

        K32 = K64.float(); H32 = H64.float()
        ref32 = torch.linalg.solve(K32, H32.squeeze(0).T).T.unsqueeze(0)
        got32 = collective.octaedrum(b, c, n).multi2(H32)
        rows.append({
            "n": n,
            "fp64_struct_vs_dense": base.fro_rel(got64, ref64),
            "fp32_struct_vs_dense": base.fro_rel(got32, ref32),
            "fp32_struct_vs_fp64": base.fro_rel(got32.double(), ref64),
            "fp32_dense_vs_fp64": base.fro_rel(ref32.double(), ref64),
        })
    return rows


# ---------------------------------------------------------------------------
# T8: native energy identity in augmented TPS interpolation
# ---------------------------------------------------------------------------


def test_t8_native_energy(seed: int = 17) -> dict:
    rng = np.random.default_rng(seed)
    n = 8; C = base.stellae_numpy(n); N = len(C)
    y = rng.standard_normal((N, 3))
    lam, beta = augmented_solve_centers(C, y, 0.0, 0.0)
    dist = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
    K = tps_phi(dist)
    energy_coeff = float(np.trace(lam.T @ K @ lam))
    energy_dual = float(np.trace(y.T @ lam))
    P = np.concatenate([np.ones((N, 1)), C], axis=1)

    A_aff = rng.standard_normal((n + 1, 3))
    y_aff = P @ A_aff
    lam_aff, _ = augmented_solve_centers(C, y_aff, 0.0, 0.0)
    return {
        "coefficient_energy": energy_coeff,
        "dual_energy": energy_dual,
        "relative_energy_identity_error": abs(energy_coeff - energy_dual) / max(abs(energy_coeff), 1e-300),
        "constraint_norm": float(np.linalg.norm(P.T @ lam)),
        "affine_coefficient_norm": float(np.linalg.norm(lam_aff)),
    }


# ---------------------------------------------------------------------------
# T9: current Euclidean damping is parameterization-dependent
# ---------------------------------------------------------------------------


def test_t9_metric_dependence(seed: int = 18) -> dict:
    rng = np.random.default_rng(seed)
    B, p = 7, 12
    J = rng.standard_normal((B, p)); r = rng.standard_normal((B, 1)); alpha = 0.8
    delta = J.T @ np.linalg.solve(J @ J.T + alpha * np.eye(B), r)
    output_correction = J @ delta

    scales = np.geomspace(0.1, 10.0, p)
    S = np.diag(scales)  # theta = S phi, so J_phi = J S
    Jphi = J @ S
    dphi = Jphi.T @ np.linalg.solve(Jphi @ Jphi.T + alpha * np.eye(B), r)
    output_correction_reparam = Jphi @ dphi

    # With alpha=0 and full row rank, both interpolate the linearized residual.
    zero_alpha_a = J @ (J.T @ np.linalg.solve(J @ J.T, r))
    zero_alpha_b = Jphi @ (Jphi.T @ np.linalg.solve(Jphi @ Jphi.T, r))
    return {
        "damped_output_correction_relative_difference": base.fro_rel(
            output_correction_reparam, output_correction
        ),
        "zero_damping_output_correction_relative_difference": base.fro_rel(
            zero_alpha_b, zero_alpha_a
        ),
        "scale_range": [float(scales.min()), float(scales.max())],
    }


# ---------------------------------------------------------------------------
# T10: TPS scale covariance is exact only modulo affine gauge
# ---------------------------------------------------------------------------


def nullspace_of_pt(P: np.ndarray) -> np.ndarray:
    _, s, Vt = np.linalg.svd(P.T, full_matrices=True)
    tol = max(P.shape) * np.finfo(float).eps * s[0]
    rank = int(np.sum(s > tol))
    return Vt[rank:].T


def test_t10_scale_gauge(seed: int = 19) -> list[dict]:
    rng = np.random.default_rng(seed)
    C = rng.standard_normal((11, 3))
    P = np.concatenate([np.ones((len(C), 1)), C], axis=1)
    Q = nullspace_of_pt(P)
    d = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
    K = tps_phi(d)
    projected = Q.T @ K @ Q
    rows = []
    for scale in [0.1, 0.5, 2.0, 10.0]:
        ds = scale * d
        Ks = tps_phi(ds)
        projected_scaled = Q.T @ Ks @ Q
        rows.append({
            "scale": scale,
            "raw_matrix_relative_difference_from_homogeneous": base.fro_rel(Ks, scale * scale * K),
            "projected_relative_error": base.fro_rel(projected_scaled, scale * scale * projected),
        })
    return rows


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def print_report(results: dict) -> None:
    print("=" * 100)
    print("PHC theory/code checks")
    print("=" * 100)
    print("\n[T1] Actual Obuchenie vs explicit GN:", results["T1_actual_GN"])
    print("\n[T2] First-batch staged trainability:", results["T2_staging"])
    print("\n[T3] Input derivatives:", results["T3_derivatives"])
    print("\n[T4] Full finite spectrum")
    for row in results["T4_finite_spectrum"]: print(row)
    print("\n[T5] Augmented gauge invariance")
    for row in results["T5_gauge_invariance"]: print(row)
    print("\n[T6] Equivariance:", results["T6_equivariance"])
    print("\n[T7] multi2 parity")
    for row in results["T7_multi2"]: print(row)
    print("\n[T8] Native energy:", results["T8_native_energy"])
    print("\n[T9] Metric dependence:", results["T9_metric_dependence"])
    print("\n[T10] TPS scale covariance modulo gauge")
    for row in results["T10_scale_gauge"]: print(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=base.DEFAULT_REPO)
    parser.add_argument("--output", type=Path, default=HERE / "theory_results.json")
    args = parser.parse_args()
    collective = base.import_upstream(args.repo)
    torch.set_default_dtype(torch.float64)

    results = {
        "metadata": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "upstream_commit": base.git_commit(args.repo),
            "torch": torch.__version__, "numpy": np.__version__,
        },
        "T1_actual_GN": test_t1_actual_gn(collective),
        "T2_staging": test_t2_first_batch_staging(collective),
        "T3_derivatives": test_t3_derivatives(collective),
        "T4_finite_spectrum": test_t4_finite_spectrum(),
        "T5_gauge_invariance": test_t5_gauge_invariance(),
        "T6_equivariance": test_t6_equivariance(collective),
        "T7_multi2": test_t7_multi2(collective),
        "T8_native_energy": test_t8_native_energy(),
        "T9_metric_dependence": test_t9_metric_dependence(),
        "T10_scale_gauge": test_t10_scale_gauge(),
    }
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(results)
    print(f"\nJSON written to {args.output}")


if __name__ == "__main__":
    main()
