"""Optional GENTLE schedules, evaluated from the original values each epoch."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class EpochDecay:
    initial: float
    final: float
    start: int
    end: int
    cosine: bool

    def __call__(self, epoch):
        if epoch <= self.start:
            return self.initial
        if epoch >= self.end:
            return self.final
        fraction = (epoch - self.start) / (self.end - self.start)
        if self.cosine:
            fraction = 0.5 * (1 - math.cos(math.pi * fraction))
        return self.initial + (self.final - self.initial) * fraction


def training_decays(params):
    decays = {}
    for name in ('bc_weight', 'policy_lr', 'qf_lr', 'context_lr'):
        enabled = params.get(name + '_decay_enabled', False)
        if not isinstance(enabled, bool):
            raise ValueError(name + '_decay_enabled must be a boolean')
        if not enabled:
            continue
        start = params.get(name + '_decay_start_itr')
        end = params.get(name + '_decay_end_itr')
        initial = params[name]
        final = params.get(name + '_final')
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError(name + ' decay requires integer epochs 0 <= start < end')
        if (not all(type(x) in (int, float) and math.isfinite(x) for x in (initial, final))
                or not 0 <= final <= initial):
            raise ValueError(name + ' decay requires finite values 0 <= final <= initial')
        decays[name] = EpochDecay(initial, final, start, end, cosine=name != 'bc_weight')
    return decays
