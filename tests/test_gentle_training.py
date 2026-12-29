"""Exercise Global, Local and Hermite configs on synthetic replay without MuJoCo."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from configs.default import default_config
from rlkit.torch import pytorch_util as ptu
from rlkit.torch.algo.gentle import GENTLE
from rlkit.torch.algo.schedules import training_decays
from rlkit.torch.autoencoder import MlpDecoder, MlpEncoder
from rlkit.torch.networks import FlattenMlp
from rlkit.torch.sac.agent import Agent
from rlkit.torch.sac.policies import TanhGaussianPolicy


def make_algorithm(config):
    args = {**default_config['algo_params'], **config['algo_params']}
    latent = config.get('latent_size', default_config['latent_size'])
    predict = args['use_next_obs_in_context']
    dim = 6 if predict else 4
    args.update(context_dim=dim, batch_size=4, replay_buffer_size=16,
                relabel_buffer_size=16, virtual_transition_batch_size=5)
    env = SimpleNamespace(observation_space=SimpleNamespace(flat_dim=2, shape=(2,)),
                          action_space=SimpleNamespace(flat_dim=1, shape=(1,)))
    encoder = MlpEncoder([8], latent, dim, output_activation=torch.tanh)
    decoder = MlpDecoder(8, 1, latent, 1, 2, 1, predict)
    policy = TanhGaussianPolicy([8], 2 + latent, latent, 1)
    agent = Agent(latent, encoder, policy, **args)
    critics = [FlattenMlp([8], 1, 3 + latent) for _ in range(2)]
    tasks = list(range(config['n_train_tasks']))
    with patch.object(GENTLE, 'init_buffer'):
        algo = GENTLE(env, tasks, [], latent, [[agent, None], *critics, decoder, None], **args)
    for buffer in (algo.train_buffer, algo.enc_replay_buffer):
        for task in tasks:
            for i in range(8):
                s = np.array([i / 10, task])
                buffer.add_sample(task, s, [s[0] + 0.1], 2., i % 2, s + 10, env_info={})
    return algo


class TrainingTest(unittest.TestCase):
    def test_experiment_presets(self):
        ptu.set_gpu_mode(False)
        root = Path(__file__).resolve().parents[1] / 'configs'
        dynamics = {'hopper-rand-params', 'walker-rand-params'}
        for group in ['43_hermite_replay_tuned', '44_hermite_range',
                      '45_hermite_balanced_consistency', '45b_hermite_count_control']:
            presets = sorted((root / group).glob('*.json'))
            self.assertEqual(len(presets), 2 if group.startswith('45b') else 6)
            for path in presets:
                with self.subTest(config=path.name, group=group):
                    config = json.loads(path.read_text())
                    expected = json.loads((root / '40_hermite' / path.name).read_text())
                    expected['exp_name'] = group
                    env = expected['env_name']
                    args = expected['algo_params']
                    if group.startswith('43'):
                        if env in dynamics or env == 'point-robot':
                            args['virtual_transition_loss_weight'] = .25
                        elif env == 'cheetah-vel':
                            args['virtual_transition_loss_weight'] = .5
                    elif group.startswith('44'):
                        if env != 'cheetah-dir':
                            args['virtual_interpolation_lambda_max'] *= 2
                    else:
                        ratio = 1/3 if env == 'cheetah-dir' else .5
                        if group.startswith('45b'):
                            self.assertIn(env, dynamics)
                            ratio = 2/7
                        args.update(consistency_loss_mode='balanced', virtual_consistency_ratio=ratio)
                        if env in dynamics:
                            args.update(n_vt=10, virtual_replay_task_limit=4)
                    self.assertEqual(config, expected)
                    torch.manual_seed(42)
                    np.random.seed(42)
                    algo = make_algorithm(config)
                    algo.itr = 0
                    indices = [i % len(algo.train_tasks) for i in range(algo.meta_batch)]
                    algo._take_step(indices, algo.sample_context(indices, b_size=4))
                    stats = algo.eval_statistics
                    count = args['n_vt']
                    self.assertEqual(stats['num_virtual_tasks'], count)
                    self.assertEqual(stats['num_virtual_transitions_added'],
                                     4 * (4 if env in dynamics else count))
                    share = args.get('virtual_consistency_ratio', count / (count + len(indices)))
                    self.assertAlmostEqual(stats['virtual_consistency_ratio'], share)
                    self.assertAlmostEqual(stats['Consistency Loss'],
                                           (1-share) * stats['real_consistency_loss']
                                           + share * stats['virtual_consistency_loss'], places=6)
                    self.assertTrue(np.isfinite(stats['hermite_edge_distance']))

    def test_mixed_behavior_preserves_task_and_replay_rng(self):
        ptu.set_gpu_mode(False)
        args = dict(data_dir='synthetic', consistency_zero_condition_ratio=.25)
        for bad in [True, -1., 1.1, float('nan')]:
            with self.assertRaisesRegex(ValueError, 'consistency_zero_condition_ratio'):
                make_algorithm(dict(n_train_tasks=2, algo_params=dict(
                    args, consistency_zero_condition_ratio=bad)))
        torch.manual_seed(13)
        algo = make_algorithm(dict(n_train_tasks=2, algo_params=args))
        z = torch.full((64, algo.latent_dim), .42)
        seen, decoded = [], []
        algo.agent.policy.register_forward_hook(
            lambda _, inputs, out: seen.append(inputs[2][:, 2:].reshape(64, 4, -1)))
        algo.context_decoder.register_forward_hook(
            lambda _, inputs, out: decoded.append(inputs[2]))
        for prob in (0., .25, 1.):
            algo.consistency_zero_condition_ratio = prob
            state = torch.get_rng_state()
            stats = {}
            ctx = algo._build_consistency_context(z, 4, [0] * 64, stats)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertFalse(ctx.requires_grad)
            expected = z[:, None, :].expand(-1, 4, -1)
            torch.testing.assert_close(decoded[-1], expected)
            mask = seen[-1][:, 0, 0] == 0
            torch.testing.assert_close(seen[-1], expected.masked_fill(mask[:, None, None], 0.))
            if prob == .25:
                self.assertTrue(mask.any() and not mask.all())
            else:
                self.assertEqual(mask.float().mean().item(), prob)
            if prob:
                self.assertEqual(stats['consistency_zero_condition_fraction'], mask.float().mean().item())
                self.assertTrue(np.isfinite(stats['consistency_action_mse']))
            else:
                self.assertFalse(stats)

    def test_new_hermite_presets(self):
        ptu.set_gpu_mode(False)
        root = Path(__file__).resolve().parents[1] / 'configs'
        groups = {
            '47_hermite_mixed_behavior': (['ant-dir', 'cheetah-vel', 'point-robot'],
                                          dict(consistency_zero_condition_ratio=.25)),
            '48_hermite_constrained': (['ant-dir', 'cheetah-vel'],
                                       dict(virtual_hermite_constrain=True)),
        }
        for group, (envs, changes) in groups.items():
            for env in envs:
                with self.subTest(group=group, env=env):
                    name = env + '-hermite.json'
                    config = json.loads((root / group / name).read_text())
                    base = json.loads((root / '40_hermite' / name).read_text())
                    base['exp_name'] = group
                    base['algo_params'].update(changes)
                    self.assertEqual(config, base)
                    torch.manual_seed(23)
                    np.random.seed(23)
                    algo = make_algorithm(config)
                    algo.itr = 0
                    indices = list(algo.train_tasks)
                    algo._take_step(indices, algo.sample_context(indices, b_size=4))
                    stats = algo.eval_statistics
                    self.assertEqual(stats['num_virtual_tasks'], algo.n_vt)
                    self.assertEqual(stats['num_virtual_transitions_added'], 4 * algo.n_vt)
                    self.assertTrue(np.isfinite(stats['Consistency Loss']))
                    if group.startswith('47'):
                        self.assertIn('consistency_zero_condition_fraction', stats)
                        self.assertNotIn('hermite_mean_alpha', stats)
                    else:
                        self.assertEqual(stats['hermite_out_of_bounds_ratio'], 0.)
                        self.assertNotIn('consistency_zero_condition_fraction', stats)
                        self.assertTrue((np.abs(algo.get_virtual_task_embeddings_for_vis(2)) <= 1).all())

    def test_consistency_reductions_and_gradients(self):
        ptu.set_gpu_mode(False)
        algo = make_algorithm(dict(n_train_tasks=2, algo_params=dict(data_dir='synthetic')))
        algo.agent.z_means = torch.zeros(2, 1)
        for mode, ratio, present in [('joint', .5, True), ('balanced', .25, True),
                                     ('balanced', 0., True), ('balanced', 1., True),
                                     ('balanced', 1., False)]:
            with self.subTest(mode=mode, ratio=ratio, virtual=present):
                algo.consistency_loss_mode = mode
                algo.virtual_consistency_ratio = ratio
                pred = torch.tensor([[1.], [3.], [5.]])[:3 if present else 2].requires_grad_()
                virtual = torch.zeros(1, 1) if present else None
                with patch.object(algo, '_build_consistency_context'), \
                        patch.object(algo, '_get_context_embedding', return_value=pred):
                    loss, replay_z = algo._compute_consistency_loss([0, 1], virtual, 4)
                self.assertFalse(replay_z.requires_grad)
                self.assertEqual(len(replay_z), int(present))
                share = (1/3 if mode == 'joint' else ratio) if present else 0.
                self.assertAlmostEqual(loss.item(), 5*(1-share) + 25*share, places=5)
                loss.backward()
                expected = [1-share, 3*(1-share), 10*share][:len(pred)]
                torch.testing.assert_close(pred.grad[:, 0], torch.tensor(expected))

    def test_consistency_options(self):
        for key, value in [('consistency_loss_mode', 'unknown'), ('virtual_consistency_ratio', -1),
                           ('virtual_consistency_ratio', float('nan')), ('virtual_consistency_ratio', 1.1),
                           ('virtual_replay_task_limit', 0), ('virtual_replay_task_limit', 1.5)]:
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                make_algorithm(dict(n_train_tasks=2, algo_params={'data_dir': 'synthetic', key: value}))

    def test_tuned_hermite(self):
        ptu.set_gpu_mode(False)
        configs = Path(__file__).resolve().parents[1] / 'configs'
        for env, limit, final_bc, final_lr in [
            ('hopper-rand-params', 0.20, 1.0, 3e-4),
            ('walker-rand-params', 0.25, 2.5, 5e-5),
            ('cheetah-vel', 0.20, 1.5, 3e-4),
        ]:
            with self.subTest(env=env):
                torch.manual_seed(42)
                np.random.seed(42)
                config = json.loads((configs / '41_hermite_tuned' / (env + '-hermite.json')).read_text())
                algo = make_algorithm(config)
                self.assertEqual(algo.hermite_options['lambda_max'], limit)
                context = algo.sample_context([0, 1], b_size=4)
                q_values = []
                for critic in (algo.qf1, algo.qf2):
                    critic.register_forward_hook(lambda _, inputs, out: q_values.append(out.detach()))
                for epoch in [0, 250, 325, 400, 499]:
                    with patch('rlkit.core.logger.push_prefix'):
                        algo._start_epoch(epoch)
                    algo.itr = epoch
                    algo.eval_statistics = None
                    algo._take_step([0, 1], context)
                    stats = algo.eval_statistics
                    alpha = 2.5 + (final_bc - 2.5) * np.clip((epoch - 250) / 150, 0., 1.)
                    fraction = (1 - np.cos(np.pi * max(0, epoch - 250) / 249)) / 2
                    lr = 3e-4 + (final_lr - 3e-4) * fraction
                    self.assertAlmostEqual(stats['bc_weight_current'], alpha)
                    self.assertAlmostEqual(stats['policy_lr_current'], lr, places=12)
                    self.assertEqual(stats['qf_lr_current'], 3e-4)
                    self.assertEqual(stats['context_lr_current'], 3e-4)
                    if epoch >= 250:  # No virtual replay weights in the policy objective.
                        q = torch.minimum(*q_values[-2:])
                        expected = -alpha * q.mean() / q.abs().mean().clamp_min(1e-6)
                        self.assertAlmostEqual(algo.loss['policy_loss'], expected.item(), places=5)

    def test_independent_lr_decays(self):
        ptu.set_gpu_mode(False)
        config = dict(n_train_tasks=4, algo_params=dict(data_dir='synthetic',
            qf_lr_decay_enabled=True, context_lr_decay_enabled=True,
            qf_lr_decay_start_itr=10, qf_lr_decay_end_itr=30,
            context_lr_decay_start_itr=20, context_lr_decay_end_itr=40))
        algo = make_algorithm(config)
        for epoch, qf_lr, context_lr in [(10, 3e-4, 3e-4), (20, 2e-4, 3e-4),
                                         (30, 1e-4, 1.65e-4), (45, 1e-4, 3e-5)]:
            with patch('rlkit.core.logger.push_prefix'):
                algo._start_epoch(epoch)
            for critic in (algo.qf1_optimizer, algo.qf2_optimizer):
                self.assertAlmostEqual(critic.param_groups[0]['lr'], qf_lr, places=12)
            self.assertAlmostEqual(algo.context_optimizer.param_groups[0]['lr'], context_lr, places=12)
            self.assertEqual(algo.policy_optimizer.param_groups[0]['lr'], 3e-4)
            self.assertEqual(algo.bc_weight, 2.5)

    def test_decay_options(self):
        self.assertEqual(training_decays({}), {})
        self.assertEqual(training_decays(default_config['algo_params']), {})
        params = dict(default_config['algo_params'], bc_weight_decay_enabled=True)
        for bad in [dict(bc_weight_decay_start_itr=400), dict(bc_weight_decay_end_itr=300.5),
                    dict(bc_weight_final=-1), dict(bc_weight_final=3), dict(bc_weight_final=float('nan')),
                    dict(bc_weight_decay_enabled='false')]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'bc_weight'):
                training_decays({**params, **bad})

    def test_training(self):
        ptu.set_gpu_mode(False)
        configs = Path(__file__).resolve().parents[1] / 'configs'
        names = {'ant-dir', 'cheetah-dir', 'cheetah-vel', 'point-robot',
                 'hopper-rand-params', 'walker-rand-params'}
        expected = names | {name + '-local' for name in names}
        self.assertEqual({p.stem for p in configs.glob('*.json')}, expected)
        for name in sorted(names):
            shared = {}
            for mode, suffix in [('global', ''), ('local', '-local'), ('hermite', '-hermite')]:
                with self.subTest(env=name, mode=mode):
                    torch.manual_seed(42)
                    np.random.seed(42)
                    folder = configs / '40_hermite' if mode == 'hermite' else configs
                    config = json.loads((folder / (name + suffix + '.json')).read_text())
                    self.assertEqual(config['env_name'], name)
                    args = config['algo_params'].copy()
                    self.assertEqual(args.pop('virtual_task_generation_mode'), mode)
                    self.assertNotIn('virtual_gaussian_noise_std', args)
                    m = args.pop('M')
                    if mode == 'global':
                        self.assertTrue(2 <= m <= config['n_train_tasks'])
                        self.assertTrue(0 < args.pop('beta') <= 1)
                        self.assertNotIn('virtual_interpolation_lambda_max', args)
                    else:
                        self.assertTrue(1 <= m < config['n_train_tasks'])
                        limit = args.pop('virtual_interpolation_lambda_max')
                        self.assertTrue(0 < limit <= 1)
                        self.assertNotIn('beta', args)
                        if mode == 'hermite':
                            self.assertGreater(args.pop('virtual_hermite_probes_per_task'), 0)
                            self.assertEqual(args.pop('virtual_hermite_strength'), 1.0)
                            local = json.loads((configs / (name + '-local.json')).read_text())
                            self.assertEqual(limit, local['algo_params']['virtual_interpolation_lambda_max'])
                    shared[mode] = {**config, 'algo_params': args}
                    algo = make_algorithm(config)
                    self.assertEqual(algo.virtual_task_generation_mode, mode)
                    self.check_steps(algo, name in ('hopper-rand-params', 'walker-rand-params'))
            self.assertEqual(shared['global'], shared['local'], msg=name)
            self.assertEqual(shared['hermite'], shared['local'], msg=name)

    def check_steps(self, algo, predict):
        self.assertEqual(algo.use_next_obs_in_context, predict)
        start = algo.virtual_transition_weight_decay_start_itr
        end = algo.virtual_transition_weight_decay_end_itr
        self.assertLess(end, algo.num_iterations)
        indices = [0, 1]
        context = algo.sample_context(indices, b_size=4)
        decoded, encoded, actor_inputs = [], [], []
        algo.context_decoder.register_forward_hook(
            lambda _, inputs, output: decoded.append((inputs, output.detach())))
        algo.agent.context_encoder.register_forward_hook(
            lambda _, inputs, output: encoded.append((inputs[0], output.detach())))
        algo.qf1.register_forward_hook(
            lambda _, inputs, output: actor_inputs.append((inputs[3].detach(), output.detach())))
        q2_values = []
        algo.qf2.register_forward_hook(lambda _, inputs, output: q2_values.append(output.detach()))
        before = algo.agent.policy.last_fc.weight.detach().clone()
        target_before = algo.agent.target_policy.last_fc.weight.detach().clone()
        algo.agent.policy.last_fc_log_std.bias.data.fill_(-1.)
        policy_actions = []
        algo.agent.policy.register_forward_hook(
            lambda _, inputs, output: policy_actions.append(output[0].detach()))
        algo.itr = start
        algo._take_step(indices, context)
        if algo.virtual_task_generation_mode == 'hermite':
            (probe_s, probe_a, probe_z), _ = decoded.pop(1)
            self.assertFalse(probe_z.requires_grad)
            self.assertEqual(probe_z.size(0), len(algo.train_tasks))
            torch.testing.assert_close(probe_s, probe_s[:1].expand_as(probe_s))
            torch.testing.assert_close(probe_a, probe_a[:1].expand_as(probe_a))
            torch.testing.assert_close(probe_a, probe_s[..., :1] + 0.1)
        self.assertFalse(torch.equal(before, algo.agent.policy.last_fc.weight))
        self.assertGreater(algo.agent.policy.last_fc_log_std.bias.grad.abs().sum().item(), 0)
        torch.testing.assert_close(policy_actions[0], decoded[1][0][1].flatten(0, 1))
        torch.testing.assert_close(policy_actions[1], actor_inputs[-1][0])
        torch.testing.assert_close(algo.agent.target_policy.last_fc.weight,
                                   target_before.lerp(algo.agent.policy.last_fc.weight, algo.soft_target_tau))
        losses = algo.loss
        self.assertEqual(losses['virtual_transition_loss_weight_current'], algo.virtual_transition_loss_weight)
        _, ((s, a, z), y), ((vs, va, vz), vy) = decoded
        torch.testing.assert_close(encoded[-1][0], torch.cat([s, a, y], -1))
        z_hat = encoded[-1][1].mean(dim=1)[len(indices):]
        torch.testing.assert_close(vz, z_hat[:, None].expand(-1, 4, -1))
        torch.testing.assert_close(va, vs[..., :1] + 0.1)
        replay = algo.virtual_transition_buffer
        count = algo.n_vt * 4
        self.assertEqual(replay.size(), count)
        np.testing.assert_allclose(replay._task_z[:count], vz.flatten(0, 1).numpy())
        np.testing.assert_allclose(replay._rewards[:count], vy[..., :1].flatten(0, 1).numpy())
        next_obs = vy[..., 1:] if predict else vs + 10
        np.testing.assert_allclose(replay._next_obs[:count], next_obs.flatten(0, 1).numpy())

        before = algo.agent.policy.last_fc.weight.detach().clone()
        target_before = algo.agent.target_policy.last_fc.weight.detach().clone()
        algo._num_steps = 1
        algo._take_step(indices, context)
        self.assertTrue(torch.equal(before, algo.agent.policy.last_fc.weight))
        self.assertTrue(torch.equal(target_before, algo.agent.target_policy.last_fc.weight))
        algo.itr = (start + end) // 2
        algo._num_steps = 2
        algo._take_step(indices, context)
        self.assertFalse(torch.equal(before, algo.agent.policy.last_fc.weight))
        w = algo.virtual_transition_loss_weight / 2
        self.assertAlmostEqual(losses['virtual_transition_weight_fraction'], 5 * w / (8 + 5 * w))
        self.assertAlmostEqual(losses['virtual_transition_loss_weight_current'], w)
        for key in ('batch_size', 'policy_q_batch_size', 'policy_bc_batch_size'):
            self.assertEqual(losses['virtual_transition_' + key], 5)
        expected = (8 * losses['real_qf_loss'] + 5 * w * losses['virtual_qf_loss']) / (8 + 5 * w)
        self.assertAlmostEqual(losses['qf_loss'], expected, places=4)
        errors = (actor_inputs[-1][0] - actor_inputs[-2][0]).square()
        expected_bc = (errors[:8].sum() + w * errors[8:].sum()) / (8 + 5 * w)
        self.assertAlmostEqual(losses['bc_loss'], expected_bc.item(), places=6)
        q = torch.minimum(actor_inputs[-1][1], q2_values[-1])
        self.assertEqual(q.shape, (13, 1))
        weighted_q = torch.cat([q[:8], w * q[8:]])
        expected_policy = -algo.bc_weight * weighted_q.sum() / weighted_q.abs().sum()
        self.assertAlmostEqual(losses['policy_loss'], expected_policy.item(), places=5)

        algo.itr = end
        algo._num_steps = 3
        algo._take_step(indices, context)
        self.assertEqual(losses['virtual_transition_loss_weight_current'], 0)
        self.assertEqual(losses['num_virtual_transitions_added'], 0)
        self.assertEqual(losses['virtual_transition_batch_size'], 0)
        self.assertEqual(losses['virtual_transition_weight_fraction'], 0)
        self.assertEqual(losses['qf_loss'], losses['real_qf_loss'])
