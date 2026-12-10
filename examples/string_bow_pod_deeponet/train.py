import os
import time

import jax
import jax.numpy as jnp
from jax.tree_util import tree_map
from jax import random
import ml_collections
import numpy as np
# from absl import logging
import wandb
import sys
sys.path.append('/home/xinmeng/pinn_string/jaxpi-main')
from flax.traverse_util import flatten_dict
from jaxpi.samplers import PreDataSamplerPOD, PreDataSamplerPOD_percentage
from jaxpi.logging import Logger
from jaxpi.utils import save_checkpoint
from jaxpi.utils import restore_checkpoint
import models
from utils import get_train_dataset
from scipy.io import loadmat

def train_and_evaluate(config: ml_collections.ConfigDict, workdir: str):
    wandb_name = (f"{config.arch.arch_name}-"
                  f"batch_ic{config.batch_size_ic}"
                  # f"wei_sch{config.weighting.scheme}-"
                  f"Tfactor{config.T_factor}_"
                  f"isph{config.is_physics}-f{config.is_physics_f}"
                  f"isreph{config.is_relax_physics}"
                  f"-isAr{config.is_data_Ar}"
                  f"-isu{config.is_data_u}"
                  f"-isic{config.is_ic}"
                  f"-isic{config.is_ic}"
                  f"-isft{config.is_finetune}"
                  f"-iswst{config.is_wst}"
                  f"-ft_st_itr{config.is_finetune_start_itr}"
                  f"-r{config.r}"
                  f"-trup{config.truncate_period}-dim{config.arch.hidden_dim}"
                  f"-loss_gt_ut{config.is_loss_gt_ut}"
                  f"-is_mul_dense{config.arch.is_multi_dense}"
                  # f"-is_enc_cnn{config.arch.is_enc_cnn}"
                  f"-is_mul_trunk{config.is_multi_trunk}"
                  f"-is_aug{config.is_augument}"
                  f"-{config.friction}"
                  f"-ds_ind{config.ds_ind_i}"
                  )
    logger = Logger()
    wandb_config = config.wandb
    wandb.init(project=wandb_config.project, name=wandb_name)

    # Get dataset
    (u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
             kappa, c, xB, xB_idx, omega, L, t_all, x_all, Nt ,
             Tmax, phi, A_r,  umean, Ar_max, phi_xx,
             u, ut, fb, vb, fb_max, vb_max, a, sigma0, sigma1, phi_xxxx,
             utt,utxx,uxx,uxxxx) = get_train_dataset(config.T_factor, config.r, [config.ds_ind_i], config.friction)

    u_max = np.max(u)
    ut_max = np.max(ut)
    u = u/u_max
    ut = ut/ut_max

    ind = int(Nt*config.truncate_period)

    u_ori = u
    ut_ori = ut
    fb_ori = fb
    vb_ori = vb


    u = u_ori[ :, :ind].squeeze()
    ut = ut_ori[:, :ind].squeeze()
    fb = fb_ori[ :ind].squeeze()
    vb = vb_ori[ :ind].squeeze()
    A_r = A_r[:, :ind].squeeze()

    import matplotlib.pyplot as plt
    A_r_ori = A_r * Ar_max[:, None]
    u_rec = phi @ A_r_ori + umean

    im = plt.imshow(u_rec[:,0:500],cmap='jet')
    plt.gca().invert_yaxis()
    plt.colorbar(im)
    plt.show()

    im = plt.imshow(u[:,0:500]* u_max,cmap='jet')
    plt.gca().invert_yaxis()
    plt.colorbar(im)
    plt.show()


    if config.is_augument:

        def compute_similarity_and_scores(u):
            """
            u: numpy array of shape (727, 225, 20)

            returns:
                sim: (20, 20) similarity matrix
                score: (20,) redundancy score
            """

            # 1. flatten spatial dims → (N, 20)
            u_flat = u.reshape(-1, u.shape[-1])  # (727*225, 20)

            # 2. normalize each column (figure)
            u_norm = u_flat / (np.linalg.norm(u_flat, axis=0, keepdims=True) + 1e-8)

            # 3. cosine similarity
            sim = u_norm.T @ u_norm  # (20, 20)

            # 4. remove self similarity
            sim_no_diag = sim - np.eye(sim.shape[0])

            # 5. redundancy score (avg similarity to others)
            score = sim_no_diag.sum(axis=1) / (sim.shape[0] - 1)

            return sim, score

        def compute_copy_numbers(score):
            # shift from [-1,1] → [0,1]
            score_pos = (score + 1) / 2

            weight = 1.0 / (score_pos + 1e-6)

            weight = weight / weight.sum()

            return weight

        u_truncate = u.reshape(u.shape[0], config.truncate_period, Nt).transpose(0, 2, 1)
        sim, score = compute_similarity_and_scores(u_truncate)
        weight = compute_copy_numbers(score)
        u_ind = np.arange(0, u_truncate.shape[1] * (u_truncate.shape[2] - 1))
        block_id = u_ind // u_truncate.shape[1]
        remainder = u_ind % u_truncate.shape[1]
        # linear interpolation of weights across a block boundary
        percentage_ind = (weight[block_id] * (u_truncate.shape[1] - remainder) / u_truncate.shape[1]
                          + weight[block_id + 1] * remainder / u_truncate.shape[1])
        percentage_ind = np.append(percentage_ind, weight[block_id[-1]])
        percentage_ind = percentage_ind / (np.sum(percentage_ind))
        plt.plot(percentage_ind)
        plt.title(f'percentage of initial value for sample {config.ds_ind_i}')
        plt.show()
        branch_sampler = iter(PreDataSamplerPOD_percentage(A_r, u, ut, Nt, batch_size=config.batch_size_ic, percentage_ind=percentage_ind))
    else:
        branch_sampler = iter(PreDataSamplerPOD(A_r, u, ut, Nt, batch_size=config.batch_size_ic))
    # Initialize model
    model = models.StringStiffLoss(config, u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
            a, kappa, c, fb, vb, xB, xB_idx, omega, L,
            x_all, u_max, ut_max, t_all, Tmax, umean, phi, Ar_max, phi_xx, sigma0, sigma1, phi_xxxx)



    # Count total trainable parameters
    params_flat = flatten_dict(model.state.params)
    n_params = sum(p.size for p in params_flat.values())

    print(f"Total trainable parameters: {n_params:,}")
    if config.is_finetune:
        # Restore model
        ckpt_path = os.path.abspath(os.path.join(workdir, config.ckpt_folder, "ckpt"))
        model.state = restore_checkpoint(model.state, ckpt_path, config.is_finetune_start_itr)
        n_devices = jax.local_device_count()
        model.state = tree_map(lambda x: jnp.array([x] * n_devices), model.state)
        # params = model.state.params

    # Initialize evaluator
    evaluator = models.StringStiffEvaluator(config, model)

    # jit warm up
    print("Waiting for JIT...")
    start_time = time.time()
    for step in range(config.training.max_steps):
        if config.is_loss_gt_ut:
            batch_branch_u, batch_branch_ut, batch_res_A_r_u, batch_res_ut = next(branch_sampler)
        else:
            batch_branch_u, batch_branch_ut, batch_res_A_r_u = next(branch_sampler)

        batch_res_A_r_u = batch_res_A_r_u[None,:]
        batch_branch_u = batch_branch_u[None, :]
        batch_branch_ut = batch_branch_ut[None, :]
        if config.is_loss_gt_ut:
            batch_res_ut = batch_res_ut[None, :]
        else:
            batch_res_ut =[]


        model.state = model.step(model.state, batch_branch_u, batch_branch_ut, batch_res_A_r_u, batch_res_ut)

        # Update weights
        if config.weighting.scheme in ["grad_norm", "ntk"]:
            if step % config.weighting.update_every_steps == 0:
                model.state = model.update_weights(model.state, batch_branch_u, batch_branch_ut, batch_res_A_r_u, batch_res_ut)

        # Log training metrics, only use host 0 to record results
        if jax.process_index() == 0:
            if step % config.logging.log_every_steps == 0:
                # Get the first replica of the state and batch
                state = jax.device_get(tree_map(lambda x: x[0], model.state))
                batch_branch_u= jax.device_get(tree_map(lambda x: x[0], batch_branch_u))
                batch_branch_ut = jax.device_get(tree_map(lambda x: x[0], batch_branch_ut))
                batch_res_A_r_u = jax.device_get(tree_map(lambda x: x[0], batch_res_A_r_u))
                batch_res_ut = jax.device_get(tree_map(lambda x: x[0], batch_res_ut))

                log_dict = evaluator(state, batch_branch_u, batch_branch_ut, batch_res_A_r_u, batch_res_ut)
                wandb.log(log_dict, step)
                end_time = time.time()
                logger.log_iter(step, start_time, end_time, log_dict)
                start_time = end_time

        # Saving
        if config.saving.save_every_steps is not None:
            if (step + 1) % config.saving.save_every_steps == 0 or (
                step + 1
            ) == config.training.max_steps:
                # ckpt_path = os.path.join(os.getcwd(), wandb_name, "ckpt")
                # save_checkpoint(model.state, ckpt_path, keep=config.saving.num_keep_ckpts)
                scratch_dir = os.environ.get("SCRATCH", "/scratch/xluan")
                ckpt_path = os.path.join(
                    scratch_dir,
                    "string_pinn_ckpts",
                    wandb_name,
                    "ckpt"
                )
                os.makedirs(ckpt_path, exist_ok=True)
                save_checkpoint(
                    model.state,
                    ckpt_path,
                    keep=config.saving.num_keep_ckpts
                )
              