import ml_collections

import jax.numpy as jnp


def get_config():
    """Get the default hyperparameter configuration."""
    config = ml_collections.ConfigDict()

    config.mode = "eval"

    # Weights & Biases
    config.wandb = wandb = ml_collections.ConfigDict()


    # Arch
    config.arch = arch = ml_collections.ConfigDict()
    arch.arch_name = "DeepONet_Bow"
    arch.num_branch_layers = 3
    arch.num_trunk_layers = 3
    arch.hidden_dim = 64  #64
    arch.out_dim = 1
    arch.activation = "tanh"

    arch.periodicity = False

    emb_t_para = 5
    emb_x_para = 5
    emb_u_para = 1
    emb_ut_para = 1

    arch.fourier_emb_t = ml_collections.ConfigDict({"embed_scale": emb_t_para, "embed_dim": 128}) #256
    arch.fourier_emb_x = ml_collections.ConfigDict({"embed_scale": emb_x_para, "embed_dim": 128})
    arch.fourier_emb_u = ml_collections.ConfigDict({"embed_scale": emb_u_para, "embed_dim": 128})  # 256
    arch.fourier_emb_ut = ml_collections.ConfigDict({"embed_scale": emb_ut_para, "embed_dim": 128})

    arch.reparam = ml_collections.ConfigDict(
        {"type": "weight_fact", "mean": 1.0, "stddev": 0.1}
    )

    # Optim
    config.optim = optim = ml_collections.ConfigDict()
    optim.optimizer = "Soap"
    optim.beta1 = 0.9
    optim.beta2 = 0.999
    optim.eps = 1e-8
    optim.learning_rate = 1e-3
    optim.decay_rate = 0.9
    optim.decay_steps = 5000
    optim.staircase = False
    optim.warmup_steps = 100
    optim.grad_accum_steps = 0
    optim.schedule_free = False

    # Training
    config.training = training = ml_collections.ConfigDict()
    training.max_steps = 1000000
    training.batch_size_per_device = 50
    config.batch_size_ic = 20

    # Weighting
    config.weighting = weighting = ml_collections.ConfigDict()
    weighting.scheme =  "grad_norm"

    config.is_finetune = False
    config.is_physics = True
    config.is_physics_f = False
    config.is_relax_physics = False
    config.is_data_u = True
    config.is_ic = False
    config.is_bc = False

    weighting.init_weights = ml_collections.ConfigDict({})
    if config.is_data_u:
        weighting.init_weights.update({
            "data_u": 1
        })
    if config.is_physics:
        weighting.init_weights.update({
            "res": 1,
        })
        if config.is_physics_f:
            weighting.init_weights.update({
                "res_f": 1,
            })
    if config.is_ic:
        weighting.init_weights.update({"ics1": 1, "ics2": 1, })
    if config.is_bc:
        weighting.init_weights.update({"bcs1": 1, "bcs2": 1, "bcs3": 1, "bcs4": 1})


    weighting.momentum = 0.9
    weighting.update_every_steps = 1000

    weighting.use_causal = False
    weighting.causal_tol = 1.0
    weighting.num_chunks = 32

    # Logging
    config.logging = logging = ml_collections.ConfigDict()
    logging.log_every_steps = 500

    logging.log_errors = False
    logging.log_losses = True
    logging.log_weights = True
    logging.log_grads = False
    logging.log_ntk = False
    logging.log_preds = True

    # Saving
    config.saving = saving = ml_collections.ConfigDict()
    saving.save_every_steps = 5000
    saving.num_keep_ckpts = 10

    # # Input shape for initializing Flax models
    config.input_dim_x = 1
    config.input_dim_t = 1
    config.input_dim_u = 727
    config.input_dim_ut = 727
    # Integer for PRNG random seed.
    config.seed = 42
    config.truncate_period = 20 #2 10

    config.T_factor = 1 # 10
    config.is_augument = True
    config.ds_ind_i = 4

    wandb.project = f"PIDeepONet-BowString"

    wandb.tag = None

    return config
