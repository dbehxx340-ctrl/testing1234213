#!/usr/bin/env python3
"""Fast regression tests for phc_audit_final.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phc_audit_final as audit  # noqa: E402
import phc_theory_checks as theory  # noqa: E402


class PHCAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = Path("/home/user/phc/repo")
        cls.collective = audit.import_upstream(cls.repo)
        torch.set_default_dtype(torch.float64)

    def test_upstream_commit(self):
        self.assertEqual(audit.git_commit(self.repo), audit.EXPECTED_COMMIT)

    def test_finite_kernel_diagonal_is_c(self):
        K = audit.build_kcc_torch(7, 5.0, 400.0, torch.float64)
        self.assertTrue(torch.allclose(torch.diag(K), torch.full((15,), 400.0)))

    def test_structured_inverse_matches_dense_small(self):
        n = 10
        torch.manual_seed(3)
        K = audit.build_kcc_torch(n, 5.0, 400.0, torch.float64)
        y = torch.randn(2 * n + 1, 3)
        ref = torch.linalg.solve(K, y)
        got = audit.apply_structured_inverse(self.collective, n, 5.0, 400.0, y)
        self.assertLess(audit.fro_rel(got, ref), 1e-11)

    def test_legacy_identity_is_not_global_identity(self):
        layer = self.collective.ApproxLayer(5.0, 400.0, 5, 5, 1, False)
        x = torch.full((1, 5), 0.5 / np.sqrt(5), dtype=torch.float64)
        y = layer.CalcIgnis(x.unsqueeze(0)).squeeze(0)
        rel = torch.linalg.norm(y - x) / torch.linalg.norm(x)
        self.assertGreater(float(rel), 1e-3)

    def test_true_omega_matches_finite_difference(self):
        result = audit.test_d3_finite_difference(self.collective)
        self.assertLess(result["W_relative_error"], 1e-6)

    def test_fast_two_mode_matches_dense(self):
        rng = np.random.default_rng(9)
        phi = lambda r: np.where(r > 0, r * r * np.log(np.clip(r, 1e-300, None)), 0.0)
        n = 8
        y = rng.standard_normal((2 * n + 1, 3))
        z, A, _, _ = audit.fast_two_mode_solve(n, y, phi)
        zd, Ad = audit.dense_saddle_solve(n, y, phi)
        x = rng.standard_normal((20, n))
        got = audit.apply_za(x, z, A, phi)
        ref = audit.apply_za(x, zd, Ad, phi)
        self.assertLess(audit.fro_rel(got, ref), 1e-11)

    def test_constant_kernel_is_rejected(self):
        y = np.ones((11, 2))
        with self.assertRaises(np.linalg.LinAlgError):
            audit.fast_two_mode_solve(5, y, lambda r: np.ones_like(r))

    def test_sign_abs_is_exact_dual_gn_change_of_basis(self):
        self.assertLess(audit.test_d5_sign_gn()["relative_delta_error"], 1e-13)

    def test_published_preparation_buffer_downcasts(self):
        result = audit.test_d6_dtype_buffer(self.collective)
        self.assertTrue(result["downcast_observed"])
        self.assertIn("failed", result["mixed_matmul"])

    def test_actual_obuchenie_is_explicit_damped_gn(self):
        result = theory.test_t1_actual_gn(self.collective)
        self.assertLess(result["relative_update_error"], 1e-12)
        self.assertLess(result["jacobian_vs_finite_difference"], 1e-6)

    def test_first_batch_updates_only_zero_output_package(self):
        result = theory.test_t2_first_batch_staging(self.collective)
        self.assertTrue(result["first_batch_only_final_nonzero"])
        self.assertTrue(result["second_batch_reaches_earlier_layers"])

    def test_input_derivative_matches_away_but_not_inside_clamp(self):
        result = theory.test_t3_derivatives(self.collective)
        self.assertLess(result["away_from_clamp_relative_error"], 1e-6)
        self.assertEqual(result["inside_clamp"]["finite_difference_dx0"], 0.0)
        self.assertGreater(result["inside_clamp"]["absolute_mismatch"], 1e-6)

    def test_augmented_interpolant_is_bc_gauge_invariant(self):
        rows = theory.test_t5_gauge_invariance()
        self.assertLess(rows[0]["offnode_vs_pure"], 1e-10)
        self.assertLess(rows[1]["offnode_vs_pure"], 1e-10)

    def test_signed_permutation_but_not_full_rotation_equivariance(self):
        result = theory.test_t6_equivariance(self.collective)
        self.assertLess(result["signed_permutation_equivariance_error"], 1e-11)
        self.assertGreater(result["arbitrary_rotation_equivariance_error"], 1e-4)

    def test_tps_scale_covariance_only_after_quotient_projection(self):
        rows = theory.test_t10_scale_gauge()
        self.assertTrue(all(row["projected_relative_error"] < 1e-12 for row in rows))
        self.assertTrue(all(row["raw_matrix_relative_difference_from_homogeneous"] > 1e-2 for row in rows))


if __name__ == "__main__":

    unittest.main(verbosity=2)
