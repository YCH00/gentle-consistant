"""Recovery and TD3+BC objectives for the two component-ablation contracts."""
import torch


def recovery_terms(predicted, targets, n_real, mask_r, mask_v, coefficient):
    targets = targets.detach()
    errors = (predicted - targets).square()
    zero = predicted.sum() * 0.0
    real = errors[:n_real].mean() if n_real else zero
    virtual = errors[n_real:].mean() if len(targets) > n_real else zero
    total_elements = errors.numel()
    fraction_r = errors[:n_real].numel() / total_elements if total_elements else 0.0
    fraction_v = errors[n_real:].numel() / total_elements if total_elements else 0.0
    lambda_r, lambda_v = coefficient * fraction_r, coefficient * fraction_v
    weighted_r, weighted_v = mask_r * lambda_r * real, mask_v * lambda_v * virtual
    return weighted_r + weighted_v, {
        "recovery_real_raw": real, "recovery_virtual_raw": virtual,
        "recovery_real_weighted": weighted_r, "recovery_virtual_weighted": weighted_v,
        "lambda_R": lambda_r, "lambda_V": lambda_v,
        "recovery_real_tasks": n_real, "recovery_virtual_tasks": len(targets) - n_real,
        "recovery_virtual_skipped": int(len(targets) == n_real),
    }


def mixing_coefficients(real, quality, virtual_weight, native):
    # Virtual terms below are means over the actual sampled batch, including
    # its per-row quality. Convert those means to native weighted sums.
    if not native:
        return 1.0, virtual_weight
    total = (real.shape[0] + virtual_weight * quality.detach().sum()).clamp(min=1e-6)
    return real.shape[0] / total, virtual_weight * quality.shape[0] / total


def critic_terms(real_errors, virtual_errors, quality, weight, mask_p, native=False):
    real = real_errors.mean()
    virtual = (quality.detach() * virtual_errors).mean() if virtual_errors.numel() else real * 0.0
    real_coef, virtual_coef = mixing_coefficients(real_errors, quality, mask_p * weight, native)
    contribution = virtual_coef * virtual
    return real_coef * real + contribution, real, virtual, contribution


def actor_terms(real_q, virtual_q, real_bc, virtual_bc, quality, weight,
                mask_p, bc_weight, virtual_bc_enabled, native=False):
    real_coef, virtual_coef = mixing_coefficients(real_q, quality, mask_p * weight, native)
    abs_q = real_q.detach().abs().mean()
    if native and virtual_q.numel():
        abs_q = real_coef * abs_q + virtual_coef * (quality.detach() * virtual_q.detach().abs()).mean()
    alpha = bc_weight / abs_q.clamp(min=1e-6)
    real_q_loss = -alpha * real_q.mean()
    virtual_q_loss = -alpha * (quality.detach() * virtual_q).mean() if virtual_q.numel() else real_q_loss * 0.0
    real_bc_loss = real_bc.mean()
    virtual_bc_loss = (quality.detach() * virtual_bc).mean() if virtual_bc.numel() else real_bc_loss * 0.0
    bc_real_coef, bc_virtual_coef = mixing_coefficients(real_bc, quality, mask_p * weight * int(virtual_bc_enabled), native)
    real_q_loss = real_coef * real_q_loss
    real_bc_loss = bc_real_coef * real_bc_loss
    q_loss = real_q_loss + virtual_coef * virtual_q_loss
    bc_loss = real_bc_loss + bc_virtual_coef * virtual_bc_loss
    return q_loss + bc_loss, {
        "actor_alpha": alpha, "actor_real_q": real_q_loss, "actor_virtual_q_raw": virtual_q_loss,
        "actor_virtual_q_weighted": virtual_coef * virtual_q_loss,
        "actor_real_bc": real_bc_loss, "actor_virtual_bc_raw": virtual_bc_loss,
        "actor_virtual_bc_weighted": bc_virtual_coef * virtual_bc_loss,
        "policy_loss": q_loss, "bc_loss": bc_loss,
    }
