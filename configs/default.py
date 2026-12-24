# all experiments should modify these settings only as needed
default_config = dict(
    env_name='cheetah-dir',
    n_train_tasks=2,
    n_eval_tasks=2,
    latent_size=5, # dimension of the latent context vector
    net_size=256, # number of units per FC layer in each network
    path_to_weights=None, # path to pre-trained weights to load into networks
    seed_list=[0], # list of random seeds
    env_params=dict(
        n_tasks=2, # number of distinct tasks in this domain, should equal sum of train and eval tasks
        randomize_tasks=True, # shuffle the tasks after creating them
        max_episode_steps=200, # built-in max episode length for this environment
    ),
    algo_params=dict(
        meta_batch=10, # number of tasks to average the gradient across
        batch_size=512, # number of transitions in the RL batch
        num_iterations=500, # number of data sampling / training iterates
        num_initial_steps=2000, # number of transitions collected per task before training
        num_tasks_sample=5, # number of randomly sampled tasks to collect data for each iteration
        num_steps_prior=400, # number of transitions to collect per task with z ~ prior
        num_steps_posterior=0, # number of transitions to collect per task with z ~ posterior
        num_extra_rl_steps_posterior=600, # number of additional transitions to collect per task with z ~ posterior that are only used to train the policy and NOT the encoder
        num_train_steps_per_itr=400, # number of meta-gradient steps taken per iteration
        num_evals=1, # number of independent evals
        num_steps_per_eval=600,  # number of transitions to eval on        
        embedding_batch_size=512, # number of transitions in the context batch
        embedding_mini_batch_size=512, # number of context transitions to backprop through (should equal the arg above except in the recurrent encoder case)
        max_path_length=200, # max path length for this environment
        discount=0.99, # RL discount factor
        soft_target_tau=0.005, # for SAC target network update
        policy_lr=3e-4, # learning rate for policy
        qf_lr=3e-4, # learning rate for q network
        context_lr=3e-4, # learning rate for context encoder
        replay_buffer_size=1000000,
        save_replay_buffer=False,
        save_algorithm=False,
        save_environment=False,
        reward_scale=5., # scale rewards before constructing Bellman update, effectively controls weight on the entropy of the policy
        sparse_rewards=False, # whether to sparsify rewards as determined in env
        use_information_bottleneck=False, # False makes latent context deterministic
        update_post_train=1, # how often to resample the context when collecting data during training (in trajectories)
        num_exp_traj_eval=1, # how many exploration trajs to collect before beginning posterior sampling at test time
        dump_eval_paths=False, # whether to save evaluation trajectories
        n_trj=50,
        sample=1, # whether to train with stochastic (noise-sampled) trajectories 
        train_epoch=1000000, # corresponding epoch of the model used to generate meta-training trajectories
        eval_epoch=1000000, # corresponding epoch of the model used to generate meta-testing trajectories
        use_next_obs_in_context=False, # include next obs in context, decoder targets, and task dynamics targets
        allow_eval=True, # if it is True, enable evaluation
        load_eval_buffer=True,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_freq=2,
        # TD3+BC alpha multiplies the normalized Q term. Lower alpha favors BC.
        bc_weight=2.5,
        bc_weight_decay_enabled=False,  # linear, indexed by zero-based epoch
        bc_weight_decay_start_itr=250,
        bc_weight_decay_end_itr=400,
        bc_weight_final=1.0,
        # Independent cosine decays. The two critics share the same schedule.
        policy_lr_decay_enabled=False,
        policy_lr_decay_start_itr=250,
        policy_lr_decay_end_itr=499,
        policy_lr_final=5e-5,
        qf_lr_decay_enabled=False,
        qf_lr_decay_start_itr=250,
        qf_lr_decay_end_itr=499,
        qf_lr_final=1e-4,
        context_lr_decay_enabled=False,
        context_lr_decay_start_itr=200,
        context_lr_decay_end_itr=499,
        context_lr_final=3e-5,
        online_sample_num=200,
        ensemble_size=7,
        relabel_buffer_size=50000,
        recon_loss_weight=10,
        relabel_data_ratio=0.95,
        num_aug_neg_tasks=3,
        n_vt=4,
        virtual_task_generation_mode='local', # local, global, gaussian, or hermite (decoder-based neighborhood graph)
        virtual_hermite_probes_per_task=8, # paired offline probes per task, capped by the context batch size
        virtual_hermite_strength=1.0, # 0: linear on the same graph, 1: full cubic Hermite
        M=1, # local: nearest-neighbor candidates; global: number of tasks mixed by Dirichlet weights
        beta=1.0, # global Dirichlet-mixing scale; unused by local interpolation
        virtual_interpolation_lambda_max=0.2, # max interpolation ratio from anchor task toward a nearby task
        virtual_interpolation_max_distance=None, # optional nearest-real-z distance filter for virtual embeddings
        virtual_gaussian_noise_std=0.05, # gaussian mode: std of isotropic noise added to real task embeddings
        consistency_loss_weight=0.5,
        virtual_transition_buffer_size=50000, # replay buffer size for decoder-generated virtual transitions
        virtual_transition_batch_size=512, # TD3+BC batch size sampled from the virtual transition buffer
        virtual_transition_loss_weight=1.0, # initial sample weight for virtual transitions in TD3+BC updates
        virtual_transition_weight_decay_start_itr=100, # linear_decay: keep initial weight until this iteration
        virtual_transition_weight_decay_end_itr=300, # linear_decay: reach final weight at this iteration
    ),
    util_params=dict(
        base_log_dir='./logs',
        use_gpu=True,
        gpu_id=0,
        debug=False, # debugging triggers printing and writes logs to debug directory
        docker=False, # TODO docker is not yet supported
        #machine='non_mujoco' #non_mujoco or mujoco, when non_mujoco is chosen, can train offline in non-mujoco environments
    ),
    algo_type='gentle'
)



