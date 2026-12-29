"""Local Hermite interpolation in z, parameterized by decoder response distance."""
import math

import torch


HERMITE_METRICS = ('hermite_fallback_ratio', 'hermite_correction_ratio',
                   'hermite_effective_ratio', 'hermite_edge_distance')
CONSTRAINT_METRICS = ('hermite_raw_out_of_bounds_ratio', 'hermite_out_of_bounds_ratio',
                      'hermite_mean_alpha')


def hermite_options(params):
    """Shared settings for training and offline checkpoint export."""
    probes = params.get('virtual_hermite_probes_per_task', 8)
    strength = float(params.get('virtual_hermite_strength', 1.0))
    constrain = params.get('virtual_hermite_constrain', False)
    if type(constrain) is not bool:
        raise ValueError('virtual_hermite_constrain must be a boolean')
    limit = float(params.get('virtual_interpolation_lambda_max', 0.2))
    radius = params.get('virtual_interpolation_max_distance')
    if type(probes) is not int or probes < 1:
        raise ValueError('virtual_hermite_probes_per_task must be a positive integer')
    if not 0 <= strength <= 1:
        raise ValueError('virtual_hermite_strength must be in [0, 1]')
    if not 0 <= limit <= 1:
        raise ValueError('Hermite virtual_interpolation_lambda_max must be in [0, 1]')
    if radius is not None and not (math.isfinite(radius) and radius >= 0):
        raise ValueError('virtual_interpolation_max_distance must be finite and non-negative')
    return dict(probes_per_task=probes, strength=strength, lambda_max=limit,
                max_distance=radius, constrain=constrain)


def feedback_distances(context, z, decoder, obs_dim, action_dim, probes_per_task):
    """Evaluate every task on the same balanced set of offline (s, a) pairs."""
    n = len(z)
    # The context was already randomly sampled. Keep each action with its state.
    pairs = context[:, :probes_per_task, :obs_dim + action_dim].flatten(0, 1)
    obs, actions = pairs.split([obs_dim, action_dim], dim=-1)
    y = decoder(obs.expand(n, -1, -1), actions.expand(n, -1, -1),
                z[:, None, :].expand(-1, len(pairs), -1))
    # Estimate scales from real feedback. Give reward and the whole next-state
    # vector equal weight, independent of the number of state coordinates.
    targets = context[..., obs_dim + action_dim:]
    scale = targets.flatten(0, 1).std(dim=0, unbiased=False).clamp_min(1e-6)
    if y.size(-1) > 1:
        scale[1:] *= math.sqrt(obs_dim)
    features = (y / scale).flatten(1)
    return torch.cdist(features, features, compute_mode='donot_use_mm_for_euclid_dist') / math.sqrt(len(pairs))


def relative_neighborhood_graph(dist):
    """Keep i--j iff no third task is strictly closer to both endpoints."""
    # [i, j, k] tests each possible intervening task k.
    blocked = torch.maximum(dist[:, None, :], dist[None, :, :]) < dist[:, :, None]
    edges = (dist > 0) & torch.isfinite(dist) & ~blocked.any(dim=-1)
    return edges.fill_diagonal_(False)


def constrain_correction(linear, candidate):
    """Largest per-sample alpha in [0, 1] keeping linear + alpha * delta in the tanh box."""
    # Linear interpolation of tanh codes is feasible up to floating point roundoff.
    base = linear.clamp(-1, 1)
    delta = candidate - base
    room = 1 - base * delta.sign()
    # Only violating coordinates can restrict alpha. Zero corrections never divide by zero.
    outside = candidate.abs() > 1
    limits = room / torch.where(outside, delta.abs(), torch.ones_like(delta))
    alpha = torch.where(outside, limits, torch.ones_like(limits)).min(dim=-1, keepdim=True).values
    # Preserve unmodified samples exactly. The final clamp handles rounding at the boundary.
    result = torch.where(alpha < 1, base + alpha * delta, candidate).clamp(-1, 1)
    return result, alpha.squeeze(-1)


def interpolate_edges(z, dist, graph, start, end, t, strength=1.0, diagnostics=None,
                      constrain=False):
    """Interpolate directed edges. t is [batch, 1] in the local unit interval."""
    chord = z[end] - z[start]
    linear = z[start] + t * chord
    degree = graph.sum(dim=1)
    # On a degree-two vertex, subtracting the known neighbor leaves the other.
    index = torch.arange(len(z), device=z.device)
    neighbor_sum = (graph * index).sum(dim=1)
    prev = torch.where(degree[start] == 2, neighbor_sum[start] - end, start)
    nxt = torch.where(degree[end] == 2, neighbor_sum[end] - start, end)
    h = dist[start, end, None]

    def tangent(center, outer, sign):
        # Average secants in feedback arc length, then rescale to [0, 1].
        # At a path endpoint the only available derivative is the edge itself.
        gap = dist[center, outer, None]
        ratio = h / torch.where(gap > 0, gap, torch.ones_like(gap))
        m = 0.5 * (chord + sign * (z[outer] - z[center]) * ratio)
        return torch.where((center == outer)[:, None], chord, m)

    m0 = tangent(start, prev, -1)
    m1 = tangent(end, nxt, 1)
    # This form reduces exactly to the chord when both tangents equal it.
    correction = t * (1 - t) * ((1 - t) * (m0 - chord) - t * (m1 - chord))
    curved = linear + strength * correction
    # Avoid arbitrary paths at forks, 3-cycles and near-collapsed probe gaps.
    unambiguous = (degree[start] <= 2) & (degree[end] <= 2) & (prev != nxt)
    # Bound the correction over the entire edge so the fallback cannot switch
    # partway through a curve. t*(1-t) <= 1/4 on the unit interval.
    max_deviation = torch.maximum((m0 - chord).norm(dim=1), (m1 - chord).norm(dim=1))
    bounded = max_deviation <= 4 * chord.norm(dim=1)
    valid = unambiguous & bounded & torch.isfinite(curved).all(dim=1)
    result = torch.where(valid[:, None], curved, linear)
    if constrain:
        raw = result
        result, alpha = constrain_correction(linear, raw)
        if diagnostics is not None:
            diagnostics['hermite_raw_out_of_bounds_ratio'] = (raw.abs() > 1).any(dim=1).float()
            diagnostics['hermite_out_of_bounds_ratio'] = (result.abs() > 1).any(dim=1).float()
            diagnostics['hermite_mean_alpha'] = alpha
    if diagnostics is not None:
        # A valid two-node edge has zero curvature without triggering a safety fallback.
        shift = (result - linear).norm(dim=1)
        relative = shift / chord.norm(dim=1).clamp_min(torch.finfo(z.dtype).tiny)
        diagnostics['hermite_fallback_ratio'] = (~valid).float()
        diagnostics['hermite_correction_ratio'] = relative
        diagnostics['hermite_effective_ratio'] = (relative > 1e-6).float()
        diagnostics['hermite_edge_distance'] = h.squeeze(1)
    return result


@torch.no_grad()
def sample_hermite_embeddings(z, context, decoder, obs_dim, action_dim, n_vt,
                              lambda_max, max_distance, probes_per_task, strength,
                              diagnostics=None, constrain=False):
    if diagnostics is not None:
        metrics = HERMITE_METRICS + CONSTRAINT_METRICS if constrain else HERMITE_METRICS
        diagnostics.update(dict.fromkeys(metrics, 0.0))
    if n_vt <= 0 or len(z) < 2:
        return None
    dist = feedback_distances(context, z, decoder, obs_dim, action_dim, probes_per_task)
    graph = relative_neighborhood_graph(dist)
    edges = graph.nonzero(as_tuple=False)
    if not len(edges):
        return None
    # Both orientations are present, so small lambda_max samples near either end.
    count = n_vt if max_distance is None else 4 * n_vt
    choice = torch.randint(len(edges), (count,), device=z.device)
    start, end = edges[choice].unbind(1)
    t = torch.rand(count, 1, device=z.device, dtype=z.dtype) * lambda_max
    per_edge = {} if diagnostics is not None else None
    candidates = interpolate_edges(z, dist, graph, start, end, t, strength, per_edge,
                                   constrain=constrain)
    keep = slice(None)
    if max_distance is not None:
        nearest = torch.cdist(candidates, z, compute_mode='donot_use_mm_for_euclid_dist').min(dim=1).values
        keep = (nearest <= max_distance).nonzero(as_tuple=True)[0][:n_vt]
        candidates = candidates[keep]
    if diagnostics is not None and len(candidates):
        # Only measure tasks actually used for consistency, after radius filtering.
        means = torch.stack([per_edge[k][keep].mean() for k in metrics])
        diagnostics.update(zip(metrics, means.tolist()))
    return candidates if len(candidates) else None
