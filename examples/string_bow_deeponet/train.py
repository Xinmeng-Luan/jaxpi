import os
import time
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from jax.tree_util import tree_map
from jax import random
import ml_collections

# from absl import logging
import wandb
import sys
sys.path.append('/home/xinmeng/pinn_string/jaxpi-main')

from jaxpi.samplers import UniformSampler, PreDataSampler, PreDataSampler_percentage
from jaxpi.logging import Logger
from jaxpi.utils import save_checkpoint
import numpy as np
import models
from utils import get_dataset
from scipy.io import loadmat

def train_and_evaluate(config: ml_collections.ConfigDict, workdir: str):
    wandb_name = (f"{config.arch.arch_name}-"
                  f"batch_ic{config.batch_size_ic}"
                  f"wei_sch{config.weighting.scheme}-"
                  f"Tfactor{config.T_factor}_"
                  f"isph{config.is_physics}-f{config.is_physics_f}"
                  f"isreph{config.is_relax_physics}"
                  f"-isu{config.is_data_u}"
                  f"-isic{config.is_ic}"
                  f"-dim{config.arch.hidden_dim}"
                  f"-period{config.truncate_period}"
                  f"-ds_ind{config.ds_ind_i}"
                  f"-is_aug{config.is_augument}"
                  )
    logger = Logger()
    wandb_config = config.wandb
    wandb.init(project=wandb_config.project, name=wandb_name)

    # Get  dataset
    (u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
             kappa, c, xB, xB_idx, omega, L, t_all, x_all, Nt ,
             Tmax,  u, ut, fb, vb,
             fb_max, vb_max, a, sigma0, sigma1,
             utt,utxx,uxx,uxxxx ) = get_dataset(config.T_factor, [config.ds_ind_i])

    u_max = np.max(u)
    ut_max = np.max(ut)
    u = u / u_max
    ut = ut / ut_max

    ind = int(Nt * config.truncate_period)
    # ind_plus = int((Nt+1)*config.truncate_period)
    u_ori = u  # (80,83,112501)
    ut_ori = ut
    fb_ori = fb
    vb_ori = vb

    u = u_ori[:, :ind].squeeze()
    ut = ut_ori[:, :ind].squeeze()
    fb = fb_ori[:ind].squeeze()
    vb = vb_ori[:ind].squeeze()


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
        branch_sampler = iter(PreDataSampler_percentage(u, ut, Nt, batch_size=config.batch_size_ic,
                                                           percentage_ind=percentage_ind))
    else:
        branch_sampler = iter(PreDataSampler(u, ut, Nt, batch_size=config.batch_size_ic))
    # Define domain
    dom = jnp.array([[0, 1], [0, 1]])
    # Define residual sampler
    if config.is_physics:
        res_sampler = iter(UniformSampler(dom, config.training.batch_size_per_device))

    # Initialize model
    model = models.StringStiffLoss(config, u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
            a, kappa, c, fb, vb, xB, omega, L, x_all, u_max, ut_max, t_all, sigma0, sigma1 ,
             Tmax)

    # Initialize evaluator
    evaluator = models.StringStiffEvaluator(config, model)

    # jit warm up
    print("Waiting for JIT...")
    start_time = time.time()
    for step in range(config.training.max_steps):

        batch_branch_u, batch_branch_ut, batch_res_u = next(branch_sampler)

        batch_res_u = batch_res_u[None,:]
        batch_branch_u = batch_branch_u[None, :]
        batch_branch_ut = batch_branch_ut[None, :]
        if config.is_physics:
            batch_res = next(res_sampler)
            batch_t = batch_res[:,:,0]
            batch_x = batch_res[:, :, 1]
        else:
            batch_t =[]
            batch_x = []
        model.state = model.step(model.state, batch_branch_u, batch_branch_ut, batch_res_u
                                 ,batch_t, batch_x)

        # Update weights
        if config.weighting.scheme in ["grad_norm", "ntk"]:
            if step % config.weighting.update_every_steps == 0:
                model.state = model.update_weights(model.state, batch_branch_u, batch_branch_ut, batch_res_u,batch_t, batch_x)

        # Log training metrics, only use host 0 to record results
        if jax.process_index() == 0:
            if step % config.logging.log_every_steps == 0:
                # Get the first replica of the state and batch
                state = jax.device_get(tree_map(lambda x: x[0], model.state))
                # batch_res = jax.device_get(tree_map(lambda x: x[0], batch_res))
                # batch_ic = jax.device_get(tree_map(lambda x: x[0], batch_ic))
                # batch_bc = jax.device_get(tree_map(lambda x: x[0], batch_bc))
                batch_branch_u= jax.device_get(tree_map(lambda x: x[0], batch_branch_u))
                batch_branch_ut = jax.device_get(tree_map(lambda x: x[0], batch_branch_ut))
                batch_res_u = jax.device_get(tree_map(lambda x: x[0], batch_res_u))

                log_dict = evaluator(state, batch_branch_u, batch_branch_ut, batch_res_u,batch_t, batch_x )
                wandb.log(log_dict, step)
                end_time = time.time()
                logger.log_iter(step, start_time, end_time, log_dict)
                start_time = end_time

        # Saving
        if config.saving.save_every_steps is not None:
            if (step + 1) % config.saving.save_every_steps == 0 or (
                step + 1
            ) == config.training.max_steps:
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