import os

import ml_collections

import jax.numpy as jnp

import matplotlib.pyplot as plt
import sys
sys.path.append('/home/xinmeng/pinn_string/jaxpi-main')

from jaxpi.utils import restore_checkpoint

import models
from utils import get_dataset


def evaluate(config: ml_collections.ConfigDict, workdir: str):

    Nx = 100
    x1 = 204e-3  # [m]
    y1 = 2e-3  # [m] (A)
    L = 653e-3  # [m]
    Nx1 = int(Nx * x1/L)
    Nx2 = int(Nx * (1-x1/L))
    x_all_1 = jnp.linspace(0, x1/L, Nx1)
    x_all_2 = jnp.linspace( x1/L,1, Nx2)
    u_t0_x_half1 = y1 / x1 * x_all_1
    u_t0_x_half2 = y1 / (x1 - L) * x_all_2 - y1 / (x1 - L)

    u_t0_x = jnp.concatenate([u_t0_x_half1, u_t0_x_half2], axis=0)
    NN = len(u_t0_x)
    ut_t0_x = jnp.zeros(NN)
    x_all = jnp.linspace(0, 1, NN)
    t_all = jnp.linspace(0, 1, NN)

    # Get  dataset
    ( u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1, _, _, gamma_prime, kappa_prime, sigma_0_prime,
      sigma_1_prime, t_pred, x_pred, u_t0_x_pred, ut_t0_x_pred, Nx1) = get_dataset(config)
    # u0 = u_ref[0, :]

    # Restore model
    model = models.StringStiffLoss(config, u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
                                   t_all, x_all, gamma_prime, kappa_prime, sigma_0_prime,
                                   sigma_1_prime, t_pred, x_pred, u_t0_x_pred, ut_t0_x_pred, Nx1)  # , ic_u_all, ic_ut_all
    # ckpt_path = os.path.join(workdir, "ckpt", config.wandb.name)
    ckpt_path = os.path.abspath(os.path.join(workdir, config.wandb.name, "ckpt"))
    # ckpt_path = os.path.join(workdir, config.wandb.name, "ckpt")
    model.state = restore_checkpoint(model.state, ckpt_path,  5000)
    params = model.state.params

    u_pred = jnp.empty((0, x_all.shape[0]))

    u_tmp = model.u_pred_fn(params, t_all * config.Tmax, x_all, u_t0_x, ut_t0_x)
    u_last = u_tmp[-1, :]
    dt = (t_all[1] - t_all[0]) * config.Tmax
    du_last_dt = jnp.gradient(u_last, dt)
    u_pred = jnp.concatenate([u_pred, u_tmp], axis=0)
    t_pred = t_all * config.Tmax
    for ii in range(1, int(1 / config.Tmax)):
        u_tmp = model.u_pred_fn(params, t_all * config.Tmax, x_all, u_last, du_last_dt)
        t_tmp = t_all * config.Tmax + config.Tmax * ii * t_all.max()
        u_pred = jnp.concatenate([u_pred, u_tmp], axis=0)
        t_pred = jnp.concatenate([t_pred, t_tmp], axis=0)

    plt.plot(t_pred, u_pred[:,Nx1])
    plt.show()



    import scipy.io as sio


    sio.savemat('deeponet_stiff_string_loss.mat', {'t': t_all * config.Tmax, 'u': u_pred[:,Nx1]})

    TT, XX = jnp.meshgrid(t_all * config.Tmax, x_all, indexing="ij")

    # Plot results
    fig = plt.figure(figsize=(6, 5))


    plt.subplot(1, 1, 1)
    plt.pcolor(TT * config.Tmax, XX, u_pred, cmap="jet")
    plt.colorbar()
    plt.xlabel("t")
    plt.ylabel("x")
    plt.title("Predicted")
    plt.tight_layout()


    # Save the figure
    save_dir = os.path.join(workdir, "figures", config.wandb.name)
    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)

    fig_path = os.path.join(save_dir, "string_deeponet.pdf")
    plt.show()
    fig.savefig(fig_path, bbox_inches="tight", dpi=300)

