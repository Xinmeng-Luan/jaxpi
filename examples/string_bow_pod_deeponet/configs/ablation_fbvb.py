import ml_collections

import jax.numpy as jnp
from scipy.io import loadmat

def get_config():
    """Get the default hyperparameter configuration."""
    config = ml_collections.ConfigDict()

    config.mode = "eval"
    config.ic_type = "sinusoidal" # sinusoidal rectangular
    config.is_multi_trunk = True
    # Weights & Biases
    config.wandb = wandb = ml_collections.ConfigDict()

    # Arch
    config.arch = arch = ml_collections.ConfigDict()
    config.is_frame = False
    is_fb_vb = False
    config.is_loss_gt_ut = False
    config.is_inverse = False
    arch.is_multi_dense = True
    arch.is_enc_cnn = False

    if config.is_multi_trunk:
        arch.arch_name = "DeepONet_POD_Bow_multi_trunk"
    else:
        arch.arch_name = "DeepONet_POD_Bow"

    arch.num_branch_layers = 3
    arch.num_trunk_layers = 3
    arch.hidden_dim = 64 #16 128 256 512
    arch.out_dim = 1
    arch.activation = "tanh"
    arch.r = 18
    config.r = arch.r


    # arch.kernel_size = 3
    # arch.periodicity = ml_collections.ConfigDict(
    #     {"period": (2 * jnp.pi, 1.0), "axis": (0, 1), "trainable": (True, False)}
    # )
    arch.periodicity = False

    emb_t_para = (1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9)

    emb_u_para = 1 #1
    emb_ut_para = 1#1

    arch.fourier_emb_t = [
        ml_collections.ConfigDict({"embed_scale": s,"embed_dim": 128})
        for s in emb_t_para
    ]
    arch.fourier_emb_u = ml_collections.ConfigDict({"embed_scale": emb_u_para, "embed_dim": 128})  # 256
    arch.fourier_emb_ut = ml_collections.ConfigDict({"embed_scale": emb_ut_para, "embed_dim": 128})
    arch.reparam = None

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
    training.max_steps = 200001#1000000

    training.batch_size_per_device = 200 #16
    config.batch_size_ic = 20#50

    # Weighting
    config.weighting = weighting = ml_collections.ConfigDict()
    weighting.scheme = "grad_norm"

    config.is_finetune = False
    config.is_physics = True
    config.is_relax_physics = False
    config.is_physics_f = False
    config.is_data_Ar = True
    config.is_data_u = True
    config.is_ic = False
    config.is_wst = False
    config.is_inv_fb_vb = False

    config.is_finetune_start_itr = 290000
    if config.is_finetune:
        config.ckpt_folder = ('DeepONet_POD_Bow_multi_trunk-batchsize_ic20weighting_schemegrad_norm-Tfactor1_isphFalse-isrephFalse-isdaTrue-isicFalse-isftFalse-iswstFalse-ft_start_itr10000-r18-isuisArTrue-trup20-dim64-ds_ind1-loss_gt_utFalse-is_mul_denseTrue')

    weighting.init_weights = ml_collections.ConfigDict({})
    if config.is_inverse:
        weighting.init_weights.update({
            "u_ob": 1,
        })
    if config.is_inv_fb_vb:
        weighting.init_weights.update({
            "fb": 1,
            "vb": 1,
        })
    if config.is_ic:
        weighting.init_weights.update({"ics1": 1, "ics2": 1, })
    if config.is_data_Ar:
        weighting.init_weights.update({
            **{f"data_Ar{i + 1}": 1 for i in range(config.r)},
        })
    if config.is_data_u:
        weighting.init_weights.update({
            "data_u": 1
        })
    if config.is_loss_gt_ut:
        weighting.init_weights.update({
            "data_ut": 1
        })
    if config.is_wst:
        weighting.init_weights.update({
            "wst": 1,
        })
    if config.is_physics:
        weighting.init_weights.update({
            "res": 1,
        })
        if config.is_physics_f:
            weighting.init_weights.update({
                "res_f": 1,
            })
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
    saving.save_every_steps = 50000
    saving.num_keep_ckpts = 2

    # # Input shape for initializing Flax models
    config.input_dim_fb = 1
    config.input_dim_vb = 1
    config.input_dim_t = 1

    config.input_dim_u = 727
    config.input_dim_ut = 727
    config.input_dim_u_ob = 225
    config.input_dim_x_ob = 1
    # config.input_dim_phi = 5

    # Integer for PRNG random seed.
    config.seed = 42
    config.truncate_period = 20 #2 10

    config.T_factor = 1 # 10
    config.ds_ind_i =0
    # config.ds_ind = [config.ds_ind_i]

    config.is_augument = True
    config.friction = 'woodhouse' # 'woodhouse' 'soft'
    wandb.project = f"PIDeepONet-BowString"

    wandb.tag = None

    return config
