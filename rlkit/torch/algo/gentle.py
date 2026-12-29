import os
import torch
import torch.optim as optim
import numpy as np
import copy
import time
import rlkit.torch.pytorch_util as ptu
from torch import nn as nn
import torch.nn.functional as F 
from torch.distributions import Dirichlet
from collections import OrderedDict
from rlkit.core import logger
from rlkit.core.eval_util import create_stats_ordered_dict
from rlkit.core.rl_algorithm import OfflineMetaRLAlgorithm
from rlkit.data_management.env_replay_buffer import MultiTaskContextBuffer
from rlkit.torch.algo.hermite import hermite_options, sample_hermite_embeddings
from rlkit.torch.algo.schedules import training_decays

VIRTUAL_TASK_MODES = ('local', 'global', 'gaussian', 'hermite')

class VirtualTaskReplayBuffer(object):
    def __init__(self, max_replay_buffer_size, obs_dim, action_dim, latent_dim):
        self._max_replay_buffer_size = int(max_replay_buffer_size)
        self._observations = np.zeros((self._max_replay_buffer_size, obs_dim), dtype=np.float32)
        self._actions = np.zeros((self._max_replay_buffer_size, action_dim), dtype=np.float32)
        self._rewards = np.zeros((self._max_replay_buffer_size, 1), dtype=np.float32)
        self._next_obs = np.zeros((self._max_replay_buffer_size, obs_dim), dtype=np.float32)
        self._terminals = np.zeros((self._max_replay_buffer_size, 1), dtype='uint8')
        self._task_z = np.zeros((self._max_replay_buffer_size, latent_dim), dtype=np.float32)
        self.clear()

    def clear(self):
        self._top = 0
        self._size = 0

    def size(self):
        return self._size

    def num_steps_can_sample(self):
        return self._size

    def add_batch(
            self,
            observations,
            actions,
            rewards,
            next_observations,
            terminals,
            task_z,
    ):
        n_samples = observations.shape[0]
        if n_samples <= 0:
            return

        if n_samples > self._max_replay_buffer_size:
            observations = observations[-self._max_replay_buffer_size:]
            actions = actions[-self._max_replay_buffer_size:]
            rewards = rewards[-self._max_replay_buffer_size:]
            next_observations = next_observations[-self._max_replay_buffer_size:]
            terminals = terminals[-self._max_replay_buffer_size:]
            task_z = task_z[-self._max_replay_buffer_size:]
            n_samples = self._max_replay_buffer_size

        indices = (np.arange(n_samples) + self._top) % self._max_replay_buffer_size
        self._observations[indices] = observations
        self._actions[indices] = actions
        self._rewards[indices] = rewards
        self._next_obs[indices] = next_observations
        self._terminals[indices] = terminals
        self._task_z[indices] = task_z
        self._top = (self._top + n_samples) % self._max_replay_buffer_size
        self._size = min(self._size + n_samples, self._max_replay_buffer_size)

    def random_batch(self, batch_size):
        assert self._size > 0
        indices = np.random.randint(0, self._size, batch_size)
        return dict(
            observations=self._observations[indices],
            actions=self._actions[indices],
            rewards=self._rewards[indices],
            next_observations=self._next_obs[indices],
            terminals=self._terminals[indices],
            task_z=self._task_z[indices],
        )

class GENTLE(OfflineMetaRLAlgorithm):
    def __init__(
            self,
            env,
            train_tasks,
            eval_tasks,
            latent_dim,
            nets,
            goal_radius=1,
            obs_normalizer=None,
            optimizer_class=optim.Adam,
            plotter=None,
            render_eval_paths=False,
            **kwargs
    ):
        super().__init__(
            env=env,
            agent=nets[0],
            train_tasks=train_tasks,
            eval_tasks=eval_tasks,
            goal_radius=goal_radius,
            obs_normalizer=obs_normalizer,
            **kwargs
        )

        self.latent_dim                     = latent_dim
        self.soft_target_tau                = kwargs['soft_target_tau']
        self.sparse_rewards                 = kwargs['sparse_rewards']
        self.use_next_obs_in_context        = kwargs['use_next_obs_in_context']
        self.policy_lr                      = kwargs['policy_lr']
        self.qf_lr                          = kwargs['qf_lr']
        self.context_lr                     = kwargs['context_lr']

        self.policy_noise                   = kwargs['policy_noise']
        self.noise_clip                     = kwargs['noise_clip']
        self.policy_freq                    = kwargs['policy_freq']
        self.bc_weight                      = kwargs['bc_weight']
        self._decays                        = training_decays(kwargs)
        self.recon_loss_weight              = kwargs['recon_loss_weight']
        self.relabel_data_ratio             = kwargs['relabel_data_ratio']
        self.relabel_buffer_size            = kwargs['relabel_buffer_size']
        self.num_aug_neg_tasks              = kwargs['num_aug_neg_tasks']
        self.max_action                     = 1.
        self.n_vt                           = kwargs.get('n_vt', 0)
        self.M                              = kwargs.get('M', 2)
        self.beta                           = kwargs.get('beta', 1.0)
        self.virtual_task_generation_mode   = kwargs.get('virtual_task_generation_mode', 'local').lower()
        if self.virtual_task_generation_mode not in VIRTUAL_TASK_MODES:
            raise ValueError(
                "virtual_task_generation_mode must be one of {}, got '{}'".format(
                    VIRTUAL_TASK_MODES, self.virtual_task_generation_mode)
            )
        if self.virtual_task_generation_mode == 'hermite':
            self.hermite_options = hermite_options(kwargs)
        self.virtual_interpolation_lambda_max = kwargs.get('virtual_interpolation_lambda_max', 0.2)
        self.virtual_interpolation_max_distance = kwargs.get('virtual_interpolation_max_distance', None)
        self.virtual_gaussian_noise_std = float(kwargs.get('virtual_gaussian_noise_std', 0.05))
        if self.virtual_gaussian_noise_std < 0.0:
            raise ValueError(
                "virtual_gaussian_noise_std must be non-negative, "
                "got {}".format(self.virtual_gaussian_noise_std)
            )
        self.consistency_loss_weight        = kwargs.get('consistency_loss_weight', 1.0)
        self.consistency_zero_condition_ratio = kwargs.get('consistency_zero_condition_ratio', 0.0)
        if (type(self.consistency_zero_condition_ratio) not in (int, float)
                or not 0 <= self.consistency_zero_condition_ratio <= 1):
            raise ValueError('consistency_zero_condition_ratio must be in [0, 1]')
        self._condition_rng = None
        self.consistency_loss_mode = kwargs.get('consistency_loss_mode', 'joint')
        self.virtual_consistency_ratio = kwargs.get('virtual_consistency_ratio', 0.5)
        self.virtual_replay_task_limit = kwargs.get('virtual_replay_task_limit')
        if self.consistency_loss_mode not in ('joint', 'balanced'):
            raise ValueError('consistency_loss_mode must be joint or balanced')
        if (type(self.virtual_consistency_ratio) not in (float, int)
                or not 0 <= self.virtual_consistency_ratio <= 1):
            raise ValueError('virtual_consistency_ratio must be in [0, 1]')
        if self.virtual_replay_task_limit is not None and (
                type(self.virtual_replay_task_limit) is not int or self.virtual_replay_task_limit < 1):
            raise ValueError('virtual_replay_task_limit must be a positive integer or None')
        self.virtual_transition_buffer_size = int(kwargs.get('virtual_transition_buffer_size', 50000))
        self.virtual_transition_batch_size  = int(kwargs.get('virtual_transition_batch_size', 512))
        self.virtual_transition_loss_weight = float(kwargs.get('virtual_transition_loss_weight', 1.0))
        self.virtual_transition_weight_decay_start_itr = int(kwargs['virtual_transition_weight_decay_start_itr'])
        self.virtual_transition_weight_decay_end_itr = int(kwargs['virtual_transition_weight_decay_end_itr'])
        if self.virtual_transition_loss_weight < 0:
            raise ValueError('virtual_transition_loss_weight must be non-negative')
        if not 0 <= self.virtual_transition_weight_decay_start_itr < self.virtual_transition_weight_decay_end_itr:
            raise ValueError('Expected 0 <= decay start < decay end')
        if self.policy_freq < 1:
            raise ValueError('policy_freq must be positive')

        self.loss                           = {}
        self.plotter                        = plotter
        self.render_eval_paths              = render_eval_paths

        self.qf1, self.qf2 = nets[1:3]
        self.target_qf1 = copy.deepcopy(self.qf1)
        self.target_qf2 = copy.deepcopy(self.qf2)
        self.context_decoder = nets[3]
        self.task_dynamics = nets[4]
        self.policy_optimizer               = optimizer_class(self.agent.policy.parameters(), lr=self.policy_lr)
        self.qf1_optimizer                  = optimizer_class(self.qf1.parameters(), lr=self.qf_lr)
        self.qf2_optimizer                  = optimizer_class(self.qf2.parameters(), lr=self.qf_lr)
        self.context_optimizer              = optimizer_class(self.agent.context_encoder.parameters(), lr=self.context_lr)

        self._set_requires_grad(self.agent.context_encoder, True)
        self._set_requires_grad(self.context_decoder, False)
        

        self._num_steps                     = 0
        self._visit_num_steps_train         = 10

        self.relabel_buffer     = MultiTaskContextBuffer(self.relabel_buffer_size, env, self.train_tasks, kwargs['context_dim'])
        self.virtual_transition_buffer = None
        if self.virtual_transition_buffer_size > 0 and self.virtual_transition_batch_size > 0:
            self.virtual_transition_buffer = VirtualTaskReplayBuffer(
                self.virtual_transition_buffer_size,
                self.obs_dim,
                self.action_dim,
                self.latent_dim,
            )

    ###### Torch stuff #####
    @property
    def networks(self):
        nets = self.agent.networks + [self.agent] + [self.context_policy, self.context_policy.policy] + [self.qf1, self.qf2, self.target_qf1, self.target_qf2, self.context_decoder]
        return nets

    def training_mode(self, mode):
        for net in self.networks:
            net.train(mode)

    def to(self, device=None):
        if device == None:
            device = ptu.device
        for net in self.networks:
            net.to(device)
        if self.task_dynamics is not None:
            self.task_dynamics.to(device)

    def print_networks(self, net):
        print('---------- Networks initialized -------------')
        num_params = 0
        for param in net.parameters():
            num_params += param.numel()
        #print(net)
        print('[Network] Total number of parameters : %.3f M' % (num_params / 1e6))
        print('-----------------------------------------------')

    def _set_requires_grad(self, module, requires_grad):
        for param in module.parameters():
            param.requires_grad = requires_grad

    def _get_virtual_transition_loss_weight(self):
        start = self.virtual_transition_weight_decay_start_itr
        end = self.virtual_transition_weight_decay_end_itr
        itr = int(getattr(self, 'itr', 0))
        remaining = max(0, end - max(start, itr))
        return self.virtual_transition_loss_weight * (remaining / (end - start))

    ##### Data handling #####
    def unpack_batch(self, batch, sparse_reward=False):
        ''' unpack a batch and return individual elements '''
        o = batch['observations'][None, ...]
        a = batch['actions'][None, ...]
        if sparse_reward:
            r = batch['sparse_rewards'][None, ...]
        else:
            r = batch['rewards'][None, ...]
        no = batch['next_observations'][None, ...]
        t = batch['terminals'][None, ...]
        return [o, a, r, no, t]
    
    def sample_sac(self, indices):
        ''' sample batch of training data from a list of tasks for training the actor-critic '''
        return self.sample_transition_batch(indices, self.batch_size)

    def sample_context(self, indices, b_size=None):
        ''' sample batch of context from a list of tasks from the replay buffer '''
        # make method work given a single task index
        if not hasattr(indices, '__iter__'):
            indices = [indices]
        batches = [ptu.np_to_pytorch_batch(self.enc_replay_buffer.random_batch(idx, batch_size=self.embedding_batch_size if b_size is None else b_size)) for idx in indices]
        context = [self.unpack_batch(batch, sparse_reward=self.sparse_rewards) for batch in batches]
        # group like elements together
        context = [[x[i] for x in context] for i in range(len(context[0]))]
        context = [torch.cat(x, dim=0) for x in context] # 5 * self.meta_batch * self.embedding_batch_size * dim(o, a, r, no, t)
        # full context consists of [obs, act, rewards, next_obs, terms]
        # if dynamics don't change across tasks, don't include next_obs
        # don't include terminals in context
        if self.use_next_obs_in_context:
            context = torch.cat(context[:-1], dim=2)
        else:
            context = torch.cat(context[:-2], dim=2)
        # self.meta_batch * self.embedding_batch_size * sum_dim(o, a, r, no, t)
        return context

    def sample_transition_batch(self, indices, b_size):
        if not hasattr(indices, '__iter__'):
            indices = [indices]
        batches = [ptu.np_to_pytorch_batch(self.train_buffer.random_batch(idx, batch_size=b_size)) for idx in indices]
        unpacked = [self.unpack_batch(batch) for batch in batches]
        unpacked = [[x[i] for x in unpacked] for i in range(len(unpacked[0]))]
        unpacked = [torch.cat(x, dim=0) for x in unpacked]
        return unpacked

    def sample_virtual_sac(self, batch_size):
        if self.virtual_transition_buffer is None:
            return None
        if self.virtual_transition_buffer.num_steps_can_sample() <= 0:
            return None
        batch_size = min(batch_size, self.virtual_transition_buffer.num_steps_can_sample())
        batch = ptu.np_to_pytorch_batch(self.virtual_transition_buffer.random_batch(batch_size))
        return batch

    @torch.no_grad()
    def add_virtual_transitions_to_buffer(self, virtual_z_hat, batch_size):
        if self.virtual_transition_buffer is None or virtual_z_hat is None or not len(virtual_z_hat):
            return 0

        # Hermite samples are already in random order. Keep the baseline write
        # volume when increasing the number of tasks used for consistency.
        virtual_z_hat = virtual_z_hat[:self.virtual_replay_task_limit]

        # Keep each offline action paired with its own state and terminal flag.
        indices = np.random.choice(self.train_tasks, size=len(virtual_z_hat), replace=True)
        obs, actions, _, next_obs, terms = self.sample_transition_batch(indices, batch_size)
        z = virtual_z_hat.detach().unsqueeze(1).expand(-1, batch_size, -1)
        prediction = self.context_decoder(obs, actions, z)
        rewards = prediction[..., :1]
        if self.use_next_obs_in_context:
            next_obs = prediction[..., 1:]

        self.virtual_transition_buffer.add_batch(*(
            ptu.get_numpy(x.flatten(0, 1))
            for x in (obs, actions, rewards, next_obs, terms, z)
        ))
        return len(indices) * batch_size

    def _product_of_gaussians(self, mus, sigmas_squared):
        sigmas_squared = torch.clamp(sigmas_squared, min=1e-7)
        sigma_squared = 1. / torch.sum(torch.reciprocal(sigmas_squared), dim=0)
        mu = sigma_squared * torch.sum(mus / sigmas_squared, dim=0)
        return mu, sigma_squared

    def _get_context_embedding(self, context, sample=False):
        params = self.agent.context_encoder(context)
        params = params.view(context.size(0), -1, self.agent.context_encoder.output_size)

        if self.agent.use_ib:
            mu = params[..., :self.latent_dim]
            sigma_squared = F.softplus(params[..., self.latent_dim:])
            z_params = [self._product_of_gaussians(m, s) for m, s in zip(torch.unbind(mu), torch.unbind(sigma_squared))]
            z_means = torch.stack([p[0] for p in z_params])
            z_vars = torch.stack([p[1] for p in z_params])
            if sample:
                posteriors = [torch.distributions.Normal(m, torch.sqrt(s)) for m, s in zip(torch.unbind(z_means), torch.unbind(z_vars))]
                z = [d.rsample() for d in posteriors]
                return torch.stack(z)
            return z_means

        return torch.mean(params, dim=1)

    @torch.no_grad()
    def _build_consistency_context(self, task_z, batch_size, anchor_task_indices, diagnostics=None):
        obs, offline_actions = self.sample_transition_batch(anchor_task_indices, batch_size)[:2]
        z = task_z.unsqueeze(1).expand(-1, batch_size, -1)
        behavior_z = z
        if self.consistency_zero_condition_ratio:
            # Draw once per context, independently of the replay and interpolation RNGs.
            if self._condition_rng is None or self._condition_rng.device != task_z.device:
                self._condition_rng = torch.Generator(device=task_z.device)
                self._condition_rng.manual_seed(torch.initial_seed() ^ 0x47)
            u = torch.rand(len(task_z), device=task_z.device, generator=self._condition_rng)
            zero = u < self.consistency_zero_condition_ratio
            behavior_z = z.masked_fill(zero[:, None, None], 0.)
        policy_inputs = torch.cat([obs, behavior_z], dim=-1).flatten(0, 1)
        actions = self.agent.policy(
            len(task_z), batch_size, policy_inputs, deterministic=True
        )[0].reshape(len(task_z), batch_size, self.action_dim)
        if diagnostics is not None and self.consistency_zero_condition_ratio:
            diagnostics['consistency_zero_condition_fraction'] = zero.float().mean().item()
            diagnostics['consistency_action_mse'] = F.mse_loss(actions, offline_actions).item()
        # The behavior may change, but the task and reconstruction target stay fixed.
        y = self.context_decoder(obs, actions, z)
        return torch.cat([obs, actions, y], dim=-1)

    @torch.no_grad()
    def _sample_virtual_task_embeddings(self, batch_size, diagnostics=None):
        if self.virtual_task_generation_mode == 'global':
            return self._sample_global_virtual_task_embeddings(batch_size)
        if self.virtual_task_generation_mode == 'gaussian':
            return self._sample_gaussian_virtual_task_embeddings(batch_size)
        if self.virtual_task_generation_mode == 'hermite':
            return self._sample_hermite_virtual_task_embeddings(batch_size, diagnostics)
        return self._sample_local_virtual_task_embeddings(batch_size)

    @torch.no_grad()
    def _sample_hermite_virtual_task_embeddings(self, batch_size, diagnostics=None):
        if self.n_vt <= 0 or len(self.train_tasks) < 2:
            return None
        context = self.sample_context(self.train_tasks, b_size=batch_size)
        z = self._get_context_embedding(context, sample=False)
        return sample_hermite_embeddings(
            z, context, self.context_decoder, self.obs_dim, self.action_dim,
            self.n_vt, diagnostics=diagnostics, **self.hermite_options)

    @torch.no_grad()
    def _sample_global_virtual_task_embeddings(self, batch_size):
        if self.n_vt <= 0 or len(self.train_tasks) == 0:
            return None

        mixing_num_tasks = max(1, int(self.M))
        beta = float(self.beta)
        virtual_zs = []
        for _ in range(self.n_vt):
            mixing_task_indices = np.random.choice(
                self.train_tasks,
                mixing_num_tasks,
                replace=True,
            )
            mixing_context = self.sample_context(mixing_task_indices, b_size=batch_size)
            mixing_task_z = self._get_context_embedding(mixing_context, sample=False)
            alpha = Dirichlet(
                torch.ones(mixing_num_tasks, device=mixing_task_z.device)
            ).sample().unsqueeze(0)
            alpha = alpha * beta - (beta - 1.0) / mixing_num_tasks
            virtual_zs.append(alpha @ mixing_task_z)

        if len(virtual_zs) == 0:
            return None
        return torch.cat(virtual_zs, dim=0)

    @torch.no_grad()
    def _sample_local_virtual_task_embeddings(self, batch_size):
        if self.n_vt <= 0 or len(self.train_tasks) <= 1:
            return None

        real_task_indices = np.asarray(self.train_tasks)
        real_context = self.sample_context(real_task_indices, b_size=batch_size)
        real_task_z = self._get_context_embedding(real_context, sample=False)
        num_real_tasks = real_task_z.size(0)
        if num_real_tasks <= 1:
            return None

        neighbor_k = min(max(1, int(self.M)), num_real_tasks - 1)
        pairwise_dist = torch.cdist(real_task_z, real_task_z)
        pairwise_dist.fill_diagonal_(float('inf'))
        nearest_neighbors = torch.topk(
            pairwise_dist,
            k=neighbor_k,
            dim=1,
            largest=False,
        ).indices

        lambda_max = max(0.0, float(self.virtual_interpolation_lambda_max))
        max_distance = self.virtual_interpolation_max_distance
        if max_distance is not None:
            max_distance = float(max_distance)

        virtual_zs = []
        max_attempts = max(self.n_vt * 4, self.n_vt)
        attempts = 0
        while len(virtual_zs) < self.n_vt and attempts < max_attempts:
            attempts += 1
            anchor_idx = np.random.randint(num_real_tasks)
            neighbor_choices = nearest_neighbors[anchor_idx]
            neighbor_z = real_task_z[neighbor_choices]
            neighbor_weights = torch.rand(1, neighbor_k, device=real_task_z.device)
            neighbor_weights = neighbor_weights / neighbor_weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
            mixed_neighbor_z = neighbor_weights @ neighbor_z
            interpolation = torch.rand(1, 1, device=real_task_z.device) * lambda_max
            candidate_z = (
                (1.0 - interpolation) * real_task_z[anchor_idx:anchor_idx + 1]
                + interpolation * mixed_neighbor_z
            )
            if max_distance is not None:
                nearest_dist = torch.norm(real_task_z - candidate_z, dim=-1).min()
                if nearest_dist.item() > max_distance:
                    continue
            virtual_zs.append(candidate_z)

        if len(virtual_zs) == 0:
            return None

        return torch.cat(virtual_zs, dim=0)

    @torch.no_grad()
    def _sample_gaussian_virtual_task_embeddings(self, batch_size):
        if self.n_vt <= 0 or len(self.train_tasks) == 0:
            return None

        base_task_indices = np.random.choice(
            self.train_tasks,
            size=self.n_vt,
            replace=True,
        )
        base_context = self.sample_context(base_task_indices, b_size=batch_size)
        base_task_z = self._get_context_embedding(base_context, sample=False)
        if self.virtual_gaussian_noise_std == 0.0:
            return base_task_z

        noise = torch.randn_like(base_task_z) * self.virtual_gaussian_noise_std
        return base_task_z + noise

    @torch.no_grad()
    def get_virtual_task_embeddings_for_vis(self, n_points):
        if self.n_vt <= 0:
            return None

        virtual_zs = []
        for _ in range(n_points):
            virtual_task_z = self._sample_virtual_task_embeddings(self.online_sample_num)
            if virtual_task_z is None:
                return None
            virtual_zs.append(ptu.get_numpy(virtual_task_z))

        if len(virtual_zs) == 0:
            return None

        virtual_zs = np.concatenate(virtual_zs, axis=0)
        return virtual_zs[np.newaxis, ...]

    def _compute_consistency_loss(self, indices, virtual_task_z, batch_size, diagnostics=None):
        # Real tasks come first. Only the virtual suffix of z_hat enters replay.
        target_z = self.agent.z_means.detach()
        anchors = np.asarray(indices)
        if virtual_task_z is not None:
            target_z = torch.cat([target_z, virtual_task_z.detach()], dim=0)
            virtual_anchors = np.random.choice(self.train_tasks, size=len(virtual_task_z))
            anchors = np.concatenate([anchors, virtual_anchors])
        context = self._build_consistency_context(target_z, batch_size, anchors, diagnostics)
        z_hat = self._get_context_embedding(context, sample=False)
        n_real = len(indices)
        n_virtual = len(z_hat) - n_real
        replay_z = z_hat[n_real:].detach()
        if self.consistency_loss_mode == 'joint' and diagnostics is None:
            return F.mse_loss(z_hat, target_z), replay_z

        real = F.mse_loss(z_hat[:n_real], target_z[:n_real])
        virtual = (F.mse_loss(z_hat[n_real:], target_z[n_real:])
                   if n_virtual else real.new_zeros(()))
        if self.consistency_loss_mode == 'joint':
            # Preserve the original reduction and gradients exactly.
            loss = F.mse_loss(z_hat, target_z)
            ratio = n_virtual / len(z_hat)
        else:
            ratio = self.virtual_consistency_ratio if n_virtual else 0.0
            loss = (1 - ratio) * real + ratio * virtual
        if diagnostics is not None:
            diagnostics.update(real_consistency_loss=real.item(),
                               virtual_consistency_loss=virtual.item(),
                               virtual_consistency_ratio=ratio,
                               num_virtual_tasks=n_virtual)
        return loss, replay_z

    def get_relabel_output(self, obs, actions, task_indices):
        with torch.no_grad():
            relabel_output, relabel_std = self.task_dynamics.step(obs, actions, task_indices, return_std=True)
        return relabel_output, relabel_std

    def make_relabel(self, _n=10):
        sample_b_s = self.embedding_batch_size * _n
        indices = np.array(self.train_tasks)
        
        context_batch = np.concatenate([self.unpack_context_batch(self.train_buffer.random_batch(idx, sample_b_s)) for idx in indices])
        context_batch = ptu.from_numpy(context_batch)
        c_mb, c_b, _ = context_batch.shape

        relabel_context = copy.deepcopy(context_batch)
        relabel_obs = relabel_context[:,:,:self.obs_dim].view(c_mb * c_b, -1)
        
        with torch.no_grad():
            relabel_actions = self.agent.get_target_policy_action(relabel_context[:,:,:self.obs_dim], context_batch, task_indices=indices, reinfer=True)

        relabel_context[:,:,self.obs_dim:self.obs_dim+self.action_dim] = relabel_actions.reshape(c_mb, c_b, -1)
        relabel_output, relabel_std = self.get_relabel_output(relabel_obs, relabel_actions, task_indices=indices)
        
        relabel_context[:,:,self.obs_dim+self.action_dim:] = relabel_output.view(c_mb, c_b, -1)
        sorted_ind = torch.argsort(relabel_std, dim=-1)
        sorted_relabel = torch.cat([relabel_context[i, sorted_ind[i], :] for i in range(c_mb)]).reshape(c_mb, c_b, -1)

        self.relabel_buffer.add_sample(indices, ptu.get_numpy(sorted_relabel))

        num_aug = self.num_aug_neg_tasks
        all_neg_indices = np.array([np.random.choice(list(indices)[0:i] + list(indices)[i+1:], num_aug, replace=False) for i in range(len(indices))])
        for i in range(num_aug):
            neg_indices = all_neg_indices[:, i]
            
            relabel_output, relabel_std = self.get_relabel_output(relabel_obs, relabel_actions, task_indices=neg_indices)
            relabel_context[:,:,self.obs_dim+self.action_dim:] = relabel_output.view(c_mb, c_b, -1)
            sorted_ind = torch.argsort(relabel_std, dim=-1)
            sorted_relabel = torch.cat([relabel_context[i, sorted_ind[i], :] for i in range(c_mb)]).reshape(c_mb, c_b, -1)

            self.relabel_buffer.add_sample(neg_indices, ptu.get_numpy(sorted_relabel))


    ##### Training #####
    def _start_epoch(self, epoch):
        super()._start_epoch(epoch)
        if not self._decays:
            return
        # Update the existing optimizers in place to retain Adam's moments.
        optimizers = {
            'policy_lr': (self.policy_optimizer,),
            'qf_lr': (self.qf1_optimizer, self.qf2_optimizer),
            'context_lr': (self.context_optimizer,),
        }
        for name, decay in self._decays.items():
            value = decay(epoch)
            setattr(self, name, value)
            if name != 'bc_weight':
                for optimizer in optimizers[name]:
                    for group in optimizer.param_groups:
                        group['lr'] = value

    def _do_training(self, indices):
        mb_size = self.embedding_mini_batch_size # NOTE: not meta batch!
        num_updates = self.embedding_batch_size // mb_size

        # zero out context and hidden encoder state
        self.agent.clear_z(num_tasks=len(indices))

        if self._n_train_steps_total % self.num_train_steps_per_itr == 0:
            self.relabel_buffer.clear(self.train_tasks)
            self.make_relabel()

        # sample context batch
        relabel_data_size = int(self.embedding_batch_size * self.relabel_data_ratio)
        context_batch = self.sample_context(indices, b_size=self.embedding_batch_size-relabel_data_size)
        relabel_context = ptu.from_numpy(self.relabel_buffer.random_batch_task(relabel_data_size, indices))
        context_batch = torch.cat([context_batch, relabel_context], dim=1)

        z_means_lst = []
        z_vars_lst = []
        for i in range(num_updates):
            context = context_batch[:, i * mb_size: i * mb_size + mb_size, :]
            self.loss['step'] = self._num_steps
            z_means, z_vars = self._take_step(indices, context)
            self._num_steps += 1
            z_means_lst.append(z_means[None, ...])
            z_vars_lst.append(z_vars[None, ...])
            # stop backprop
            self.agent.detach_z()
            torch.cuda.empty_cache()
        z_means = np.mean(np.concatenate(z_means_lst), axis=0)
        z_vars = np.mean(np.concatenate(z_vars_lst), axis=0)
        return z_means, z_vars

    def _min_q(self, t, b, obs, actions, task_z):
        q1 = self.qf1(t, b, obs, actions, task_z.detach())
        q2 = self.qf2(t, b, obs, actions, task_z.detach())
        min_q = torch.min(q1, q2)
        return min_q

    def _update_target_network(self, f, target_f):
        ptu.soft_update_from_to(f, target_f, self.soft_target_tau)

    def get_epoch_snapshot(self, epoch):
        # NOTE: overriding parent method which also optionally saves the env
        snapshot = OrderedDict(
            qf1=self.qf1.state_dict(),
            qf2=self.qf2.state_dict(),
            target_qf1=self.target_qf1.state_dict(),
            target_qf2=self.target_qf2.state_dict(),
            policy=self.agent.policy.state_dict(),
            target_policy=self.agent.target_policy.state_dict(),
            context_encoder=self.agent.context_encoder.state_dict(),
            context_decoder=self.context_decoder.state_dict()
        )
        return snapshot

    def load_epoch_model(self, epoch, log_dir):
        path = log_dir
        try:
            self.agent.context_encoder.load_state_dict(torch.load(os.path.join(path, 'context_encoder_itr_{}.pth'.format(epoch))))
            self.agent.policy.load_state_dict(torch.load(os.path.join(path, 'policy_itr_{}.pth'.format(epoch))))
            self.agent.target_policy.load_state_dict(torch.load(os.path.join(path, 'target_policy_itr_{}.pth'.format(epoch))))
            self.qf1.load_state_dict(torch.load(os.path.join(path, 'qf1_itr_{}.pth'.format(epoch))))
            self.qf2.load_state_dict(torch.load(os.path.join(path, 'qf2_itr_{}.pth'.format(epoch))))
            self.target_qf1.load_state_dict(torch.load(os.path.join(path, 'target_qf1_itr_{}.pth'.format(epoch))))
            self.target_qf2.load_state_dict(torch.load(os.path.join(path, 'target_qf2_itr_{}.pth'.format(epoch))))
            return True
        except:
            print("epoch: {} is not ready".format(epoch))
            return False
    
    def _take_step(self, indices, context):
        obs_dim = int(np.prod(self.env.observation_space.shape))
        action_dim = int(np.prod(self.env.action_space.shape))
        reward_in_context = context[:, :, obs_dim + action_dim].cpu().numpy()
        self.loss["non_sparse_ratio"] = len(reward_in_context[np.nonzero(reward_in_context)]) / np.size(reward_in_context)

        obs, actions, rewards, next_obs, terms = self.sample_sac(indices)
        self.agent.infer_posterior(context, task_indices=indices)
        c_b = context.size(1)
        r_next_s = context[...,obs_dim+action_dim:]
        context_task_z = self.agent.z.unsqueeze(1).expand(-1, c_b, -1)
        pred_r_next_s = self.context_decoder(context[...,:obs_dim], context[...,obs_dim:obs_dim+action_dim], context_task_z)
        recon_loss = torch.mean((r_next_s - pred_r_next_s)**2)
        virtual_weight = self._get_virtual_transition_loss_weight()
        # Follow the existing progress.csv convention: first update of each epoch.
        diagnostics = {} if self.eval_statistics is None else None
        virtual_task_z = self._sample_virtual_task_embeddings(c_b, diagnostics)
        consistency_loss, virtual_z_hat = self._compute_consistency_loss(
            indices, virtual_task_z, c_b, diagnostics)
        num_virtual_transitions_added = 0
        if virtual_weight > 0:
            num_virtual_transitions_added = self.add_virtual_transitions_to_buffer(virtual_z_hat, c_b)
        context_loss = self.recon_loss_weight * recon_loss
        self.loss['recon_loss'] = recon_loss.item()
        self.loss['context_loss'] = context_loss.item()
        self.loss['consistency_loss'] = consistency_loss.item()
        self.loss['num_virtual_tasks'] = 0 if virtual_task_z is None else len(virtual_task_z)
        self.loss['num_virtual_transitions_added'] = num_virtual_transitions_added
        self.loss['virtual_transition_loss_weight_current'] = virtual_weight
        self.loss['virtual_transition_buffer_size'] = (
            0 if self.virtual_transition_buffer is None else self.virtual_transition_buffer.size()
        )
        encoder_total_loss = context_loss + self.consistency_loss_weight * consistency_loss
        
        self.context_optimizer.zero_grad()
        encoder_total_loss.backward()
        self.context_optimizer.step()
        
        # TD3+BC uses one batch and one set of sample weights for all three terms.
        real_sac_batch_size = obs.size(0) * obs.size(1)
        task_z = self.agent.z.detach().repeat_interleave(obs.size(1), dim=0)
        batch = [x.flatten(0, 1) for x in (obs, actions, rewards, next_obs, terms)] + [task_z]
        critic_weights = rewards.new_ones(real_sac_batch_size, 1)
        virtual_batch_size = 0
        virtual_batch = self.sample_virtual_sac(self.virtual_transition_batch_size) if virtual_weight > 0 else None
        if virtual_batch is not None:
            keys = ('observations', 'actions', 'rewards', 'next_observations', 'terminals', 'task_z')
            batch = [torch.cat([real, virtual_batch[key]], dim=0) for real, key in zip(batch, keys)]
            virtual_batch_size = virtual_batch['actions'].size(0)
            virtual_weights = rewards.new_full((virtual_batch_size, 1), virtual_weight)
            critic_weights = torch.cat([critic_weights, virtual_weights], dim=0)

        critic_obs, critic_actions, critic_rewards, critic_next_obs, critic_terms, critic_task_z = batch
        critic_batch_size = critic_obs.size(0)
        critic_weight_sum = critic_weights.sum().clamp(min=1e-6)

        # Match GENTLE's reparameterized actor and zero-based update schedule.
        update_actor = self._num_steps % self.policy_freq == 0
        with torch.set_grad_enabled(update_actor):
            policy_inputs = torch.cat([critic_obs, critic_task_z], dim=-1)
            new_actions, policy_mean = self.agent.policy(
                1, critic_batch_size, policy_inputs, reparameterize=True, return_log_prob=True
            )[:2]

        q1_pred = self.qf1(1, critic_batch_size, critic_obs, critic_actions, critic_task_z.detach())
        q2_pred = self.qf2(1, critic_batch_size, critic_obs, critic_actions, critic_task_z.detach())
        with torch.no_grad():
            next_actions = self.agent.get_target_policy_action(
                critic_next_obs.unsqueeze(0), None, given_z=critic_task_z
            )
            noise = (torch.randn_like(next_actions) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            critic_next_actions = (next_actions + noise).clamp(-self.max_action, self.max_action)
            target_q1 = self.target_qf1(
                1,
                critic_batch_size,
                critic_next_obs,
                critic_next_actions,
                critic_task_z,
            )
            target_q2 = self.target_qf2(
                1,
                critic_batch_size,
                critic_next_obs,
                critic_next_actions,
                critic_task_z,
            )
            target_q = torch.min(target_q1, target_q2)
            # scale rewards for Bellman update
            target_q = critic_rewards * self.reward_scale + (1. - critic_terms) * self.discount * target_q

        qf_element_loss = (q1_pred - target_q) ** 2 + (q2_pred - target_q) ** 2
        qf_loss = (qf_element_loss * critic_weights).sum() / critic_weight_sum
        real_qf_loss = torch.mean(qf_element_loss[:real_sac_batch_size])
        virtual_qf_loss = qf_loss.new_zeros(())
        if virtual_batch_size > 0:
            virtual_qf_loss = torch.mean(qf_element_loss[real_sac_batch_size:])
        self.qf1_optimizer.zero_grad()
        self.qf2_optimizer.zero_grad()
        qf_loss.backward()
        self.loss["qf_loss"] = qf_loss.item()
        self.loss["real_qf_loss"] = real_qf_loss.item()
        self.loss["virtual_qf_loss"] = virtual_qf_loss.item()
        self.loss["virtual_transition_batch_size"] = virtual_batch_size
        virtual_mass = virtual_batch_size * virtual_weight
        self.loss["virtual_transition_weight_fraction"] = virtual_mass / (real_sac_batch_size + virtual_mass)
        self.loss["q_target"] = torch.mean(target_q).item()
        self.loss["q1_pred"] = torch.mean(q1_pred).item()
        self.loss["q2_pred"] = torch.mean(q2_pred).item()
        self.qf1_optimizer.step()
        self.qf2_optimizer.step()
        self._set_requires_grad(self.qf1, False)
        self._set_requires_grad(self.qf2, False)
        with torch.set_grad_enabled(update_actor):
            q = self._min_q(1, critic_batch_size, critic_obs, new_actions, critic_task_z)
            weighted_abs_q = (q.detach().abs() * critic_weights).sum() / critic_weight_sum
            lmbda = self.bc_weight / weighted_abs_q.clamp(min=1e-6)
            policy_loss = -lmbda * (q * critic_weights).sum() / critic_weight_sum
            bc_errors = (new_actions - critic_actions).square().mean(dim=1, keepdim=True)
            bc_loss = (bc_errors * critic_weights).sum() / critic_weight_sum
            policy_total_loss = policy_loss + bc_loss

        virtual_bc_loss = bc_errors[real_sac_batch_size:].mean() if virtual_batch_size else bc_loss.new_zeros(())
        self.loss["policy_loss"] = policy_loss.item()
        self.loss["bc_loss"] = bc_loss.item()
        self.loss["virtual_transition_bc_mse"] = virtual_bc_loss.item()
        self.loss["actor_updated"] = int(update_actor)
        self.loss["virtual_transition_policy_q_batch_size"] = virtual_batch_size
        self.loss["virtual_transition_policy_bc_batch_size"] = virtual_batch_size
        self.loss['encoder_total_loss'] = encoder_total_loss.item()
        self.loss['policy_total_loss'] = policy_total_loss.item()

        if update_actor:
            self.policy_optimizer.zero_grad()
            policy_total_loss.backward()
            self.policy_optimizer.step()
            self._update_target_network(self.qf1, self.target_qf1)
            self._update_target_network(self.qf2, self.target_qf2)
            self._update_target_network(self.agent.policy, self.agent.target_policy)
        self._set_requires_grad(self.qf1, True)
        self._set_requires_grad(self.qf2, True)

        # save some statistics for eval
        if self.eval_statistics is None:
            self.eval_statistics = OrderedDict()

            for i in range(len(self.agent.z_means[0])):
                z_mean = ptu.get_numpy(self.agent.z_means[0][i])
                name = 'Z mean train' + str(i)
                self.eval_statistics[name] = z_mean
            z_sig = np.mean(ptu.get_numpy(self.agent.z_vars[0]))
            self.eval_statistics['Z variance train'] = z_sig
            self.eval_statistics['task idx'] = indices[0]
            self.eval_statistics['Recon Loss'] = ptu.get_numpy(recon_loss)
            self.eval_statistics['Consistency Loss'] = ptu.get_numpy(consistency_loss)
            self.eval_statistics.update(diagnostics)
            self.eval_statistics['num_virtual_transitions_added'] = num_virtual_transitions_added
            self.eval_statistics['Policy Loss'] = np.mean(ptu.get_numpy(
                policy_loss
            ))
            self.eval_statistics['Policy Total Loss'] = np.mean(ptu.get_numpy(
                policy_total_loss
            ))
            self.eval_statistics['BC Loss'] = np.mean(ptu.get_numpy(
                bc_loss
            ))
            if self._decays:
                self.eval_statistics['bc_weight_current'] = self.bc_weight
                self.eval_statistics['policy_lr_current'] = self.policy_optimizer.param_groups[0]['lr']
                self.eval_statistics['qf_lr_current'] = self.qf1_optimizer.param_groups[0]['lr']
                self.eval_statistics['context_lr_current'] = self.context_optimizer.param_groups[0]['lr']
            self.eval_statistics['QF Loss'] = np.mean(ptu.get_numpy(qf_loss))
            self.eval_statistics['virtual_transition_weight_fraction'] = self.loss['virtual_transition_weight_fraction']
            self.eval_statistics['Virtual Transition QF Loss'] = np.mean(ptu.get_numpy(
                virtual_qf_loss
            ))
            self.eval_statistics['Virtual Transition BC MSE'] = np.mean(ptu.get_numpy(
                virtual_bc_loss
            ))
            self.eval_statistics.update(create_stats_ordered_dict('Q Predictions',  ptu.get_numpy(q1_pred)))
            self.eval_statistics.update(create_stats_ordered_dict('Policy mu',      ptu.get_numpy(policy_mean)))
        return ptu.get_numpy(self.agent.z_means), ptu.get_numpy(self.agent.z_vars)
    
