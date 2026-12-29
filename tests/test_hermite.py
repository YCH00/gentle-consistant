import unittest

import torch

from rlkit.torch.algo.hermite import (
    constrain_correction, feedback_distances, hermite_options, interpolate_edges,
    relative_neighborhood_graph, sample_hermite_embeddings,
)


class HermiteTest(unittest.TestCase):
    def setUp(self):
        self.z = torch.tensor([[0., 0.], [1., 1.], [2., 1.], [3., 0.]])
        coords = torch.tensor([0., 2., 3., 5.])
        self.dist = (coords[:, None] - coords).abs()
        self.graph = relative_neighborhood_graph(self.dist)

    def test_nonuniform_path(self):
        self.assertEqual(self.graph.nonzero().tolist(),
                         [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]])
        t = torch.tensor([[0.], [0.5], [1.], [0.25]])
        i = torch.ones(len(t), dtype=torch.long)
        j = i + 1
        curve = interpolate_edges(self.z, self.dist, self.graph, i, j, t)
        # h = 1 with adjacent gaps 2, so m0=(.75,.25), m1=(.75,-.25).
        torch.testing.assert_close(curve[:3], torch.tensor([[1., 1.], [1.5, 1.0625], [2., 1.]]))
        torch.testing.assert_close(curve, interpolate_edges(self.z, self.dist, self.graph, j, i, 1 - t))
        line = interpolate_edges(self.z, self.dist, self.graph, i, j, t, strength=0.)
        torch.testing.assert_close(line, self.z[i].lerp(self.z[j], t))

    def test_equal_spacing_and_boundary(self):
        x = torch.arange(4.)
        dist = (x[:, None] - x).abs()
        i = torch.tensor([0, 1])
        mid = interpolate_edges(self.z, dist, self.graph, i, i + 1, torch.full((2, 1), .5))
        torch.testing.assert_close(mid, torch.tensor([[.5, .5625], [1.5, 1.125]]))

    def test_branch_and_two_tasks_are_linear(self):
        for n in (2, 4):
            dist = torch.full((n, n), 2.)
            dist[0, :] = dist[:, 0] = 1.
            graph = relative_neighborhood_graph(dist.fill_diagonal_(0.))
            i = torch.tensor([0])
            mid = interpolate_edges(self.z[:n], dist, graph, i, i + 1, torch.tensor([[.4]]))
            torch.testing.assert_close(mid, torch.tensor([[.4, .4]]))

    def test_feedback_uses_decoder_and_shared_probes(self):
        context = torch.randn(4, 5, 4)
        def decoder(obs, action, z):
            self.assertEqual(tuple(obs.shape), (4, 8, 1))
            torch.testing.assert_close(obs[0], context[:, :2, :1].flatten(0, 1))
            torch.testing.assert_close(action, action[:1].expand_as(action))
            return torch.cat([action, obs + z[..., 1:]], dim=-1)

        d = feedback_distances(context, self.z, decoder, 1, 1, 2)
        self.assertEqual(d[0, 3].item(), 0.)
        self.assertGreater(d[0, 1].item(), 0.)

    def test_sampler_and_empty_cases(self):
        context = torch.zeros(4, 2, 3)
        z = self.z.requires_grad_()
        def sample(n, count, decoder, radius=None):
            return sample_hermite_embeddings(z[:n], context[:n], decoder, 1, 1,
                                             count, .2, radius, 8, 1.)

        decoder = lambda obs, action, codes: codes[..., :1]
        torch.manual_seed(11)
        out = sample(4, 10, decoder)
        self.assertEqual(tuple(out.shape), (10, 2))
        self.assertFalse(out.requires_grad)
        self.assertTrue(torch.isfinite(out).all())
        self.assertIsNone(sample(1, 10, decoder))
        self.assertIsNone(sample(4, 0, decoder))
        self.assertIsNone(sample(4, 10, lambda obs, action, codes: obs))
        self.assertIsNone(sample(4, 10, decoder, radius=0.))

    def test_bad_options(self):
        for key, value in [('virtual_hermite_probes_per_task', 0),
                           ('virtual_hermite_constrain', 'false'),
                           ('virtual_hermite_strength', 1.1),
                           ('virtual_interpolation_lambda_max', -1),
                           ('virtual_interpolation_max_distance', -1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                hermite_options({key: value})

    def test_constraint_scales_the_whole_vector(self):
        line = torch.tensor([[.75, -.5, .25], [1., 0., 0.], [-1., .5, 0.],
                             [0., 0., 0.], [.5, -.5, .25]])
        raw = torch.tensor([[1.25, -2.5, .25], [1.1, .7, 0.], [-.5, .6, 0.],
                            [-2., 2., 1.], [.5, -.5, .25]])
        result, alpha = constrain_correction(line, raw)
        torch.testing.assert_close(alpha, torch.tensor([.25, 0., 1., .5, 1.]))
        torch.testing.assert_close(result, line + alpha[:, None] * (raw - line))
        self.assertTrue(torch.equal(result[2], raw[2]))
        self.assertTrue((result.abs() <= 1).all())

    def test_constrained_sampler_and_metrics(self):
        z = self.z.clone()
        z[:, 0] = (z[:, 0] - 1.5) / 2
        z[:, 1] *= .97
        context = torch.zeros(4, 2, 3)
        context[..., 2] = z[:, :1]
        def sample(enabled, radius=None):
            params = hermite_options(dict(virtual_hermite_constrain=enabled,
                                          virtual_interpolation_lambda_max=1.,
                                          virtual_interpolation_max_distance=radius))
            torch.manual_seed(23)
            stats = {}
            result = sample_hermite_embeddings(
                z, context, lambda s, a, code: code[..., :1], 1, 1, 128,
                diagnostics=stats, **params)
            return result, stats
        raw, _ = sample(False)
        bounded, stats = sample(True)
        outside = (raw.abs() > 1).any(dim=1)
        self.assertTrue(outside.any())
        self.assertTrue(torch.equal(raw[~outside], bounded[~outside]))
        self.assertTrue((bounded.abs() <= 1).all())
        self.assertEqual(stats['hermite_raw_out_of_bounds_ratio'], outside.float().mean().item())
        self.assertEqual(stats['hermite_out_of_bounds_ratio'], 0.)
        self.assertTrue(0 < stats['hermite_mean_alpha'] < 1)
        empty, zeros = sample(True, 0.)
        self.assertIsNone(empty)
        self.assertEqual(stats.keys(), zeros.keys())
        self.assertTrue(all(v == 0 for v in zeros.values()))

    def test_diagnostics_distinguish_linear_and_fallback(self):
        i = torch.tensor([1])
        t = torch.tensor([[.5]])
        stats = {}
        interpolate_edges(self.z, self.dist, self.graph, i, i + 1, t, diagnostics=stats)
        self.assertEqual(stats['hermite_correction_ratio'].item(), .0625)
        self.assertEqual(stats['hermite_effective_ratio'].item(), 1)
        self.assertEqual(stats['hermite_edge_distance'].item(), 1)
        for n in (2, 4):
            dist = torch.full((n, n), 2.)
            dist[0, :] = dist[:, 0] = 1.
            graph = relative_neighborhood_graph(dist.fill_diagonal_(0.))
            interpolate_edges(self.z[:n], dist, graph, i - 1, i, t, diagnostics=stats)
            self.assertEqual(stats['hermite_fallback_ratio'].item(), float(n == 4))
            self.assertEqual(stats['hermite_effective_ratio'].item(), 0)

    def test_diagnostics_measure_retained_tasks_and_do_not_resample(self):
        stats = {}
        context = torch.zeros(4, 2, 3)
        decoder = lambda obs, action, codes: codes[..., :1]
        def sample(radius, diagnostics):
            torch.manual_seed(11)
            return sample_hermite_embeddings(self.z, context, decoder, 1, 1, 32,
                                             .5, radius, 2, 1., diagnostics)
        tasks = sample(.1, stats)
        self.assertTrue(torch.equal(tasks, sample(.1, None)))
        self.assertTrue(0 < len(tasks) < 32)
        self.assertAlmostEqual(stats['hermite_edge_distance'], 1e6, delta=1)
        self.assertIsNone(sample(0., stats))
        self.assertEqual(len(stats), 4)
        self.assertTrue(all(v == 0 for v in stats.values()))
