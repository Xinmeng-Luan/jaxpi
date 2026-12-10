import os
from jax import  vmap
import ml_collections
import numpy as np
import jax.numpy as jnp
import pickle
import matplotlib.pyplot as plt
import sys
from jaxpi.samplers import PreDataSamplerPOD, PreDataSamplerPOD_gt_ut
sys.path.append('/home/xinmeng/pinn_string/jaxpi-main')

from jaxpi.utils import restore_checkpoint

import models
from utils import get_train_dataset
from scipy.io.wavfile import write
import sounddevice as sd

# file_names = {
#     # "no physics": f"DeepONet_POD_Bow_multi_trunk-batch_ic20wei_schgrad_norm-Tfactor1_isphFalse-fFalseisrephFalse-"
#     #               f"isArTrue-isuTrue-isicFalse-r18-trup20-dim64-is_mul_trTrue-is_augTrue-ds_ind{index}",
#     # "no POD": f"DeepONet_Bow-batch_ic20wei_schgrad_norm-Tfactor1_isphTrue-fFalseisrephFalse-isuTrue-isicFalse-"
#     #           f"dim64-period20-ds_ind{index}-is_augTrue",
#     # "no multi-scale": f"DeepONet_POD_Bow-batch_ic20wei_schgrad_norm-Tfactor1_isphTrue-fFalseisrephFalse-isArTrue-"
#     #                   f"isuTrue-isicFalse-r18-trup20-dim64-is_mul_trFalse-is_augTrue-ds_ind{index}",
#     "PROMO": f"augtrue/DeepONet_POD_Bow_multi_trunk-batch_ic20wei_schgrad_norm-Tfactor1_isphTrue-fFalseisrephFalse-"
#              f"isArTrue-isuTrue-isicFalse-r18-trup20-dim64-is_mul_trTrue-is_augTrue-ds_ind{index}",
# }

def evaluate(config: ml_collections.ConfigDict, workdir: str):
    for ds_ind_i in [11]:  # 0,1,...,15
        print(f"Evaluating ds_ind={ds_ind_i}")
        eval_single(config, workdir, ds_ind_i)


def eval_single(
        config: ml_collections.ConfigDict,
        workdir: str,
        ds_ind_i: int,):
    # is_physics = False
    show_fig = False

    # Get  dataset
    (u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
             kappa, c, xB, xB_idx, omega, L, t_all, x_all, Nt ,
             Tmax, phi, A_r,  umean, Ar_max, phi_xx,
             u, ut, fb, vb, fb_max, vb_max, a, sigma0, sigma1, phi_xxxx,
             utt,utxx,uxx,uxxxx) = get_train_dataset(config.T_factor, config.r, [ds_ind_i])

    u_max = np.max(u)
    ut_max = np.max(ut)
    u = u/u_max
    ut = ut/ut_max

    ind = int(Nt*40)
    # ind = int(Nt * config.truncate_period)
    # ind_plus = int((Nt+1)*config.truncate_period)
    u_ori = u #(80,83,112501)
    ut_ori = ut
    fb_ori = fb #(80,112501)
    vb_ori = vb

    u = u_ori[ :, :ind].squeeze()
    ut = ut_ori[:, :ind].squeeze()
    fb = fb_ori[ :ind].squeeze()
    vb = vb_ori[ :ind].squeeze()
    A_r = A_r[:, :ind].squeeze()


    # Restore model
    model = models.StringStiffLoss(config, u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
            a, kappa, c, fb, vb, xB, xB_idx, omega, L,
            x_all, u_max, ut_max, t_all, Tmax, umean, phi, Ar_max, phi_xx, sigma0, sigma1, phi_xxxx)

    is_aug = True
    if is_aug:
        dir = (f'ckpt_server/DeepONet_POD_Bow_multi_trunk-batch_ic20Tfactor1_isphTrue-fFalseisrephFalse-isArTrue-'
               f'isuTrue-isicFalse-isicFalse-isftFalse-iswstFalse-ft_st_itr290000-r18-trup20-'
               f'dim64-loss_gt_utFalse-is_mul_denseTrue-is_mul_trunkTrue-is_augTrue-'
               f'woodhouse-ds_ind{ds_ind_i}')
    ckpt_path = os.path.abspath(os.path.join(workdir, dir, "ckpt"))
    model.state = restore_checkpoint(model.state, ckpt_path,  200000)
    params = model.state.params



    # ============================================================
    # Evaluation cases
    # ============================================================
    # frame_alpha^beta
    eval_case = {
        "start1": [0] ,
        "end1": [ 40],
        # "start2": [0, 5, 10, 15, 20, 25, 30, 35],
        # "end2": [5, 10, 15, 20, 25, 30, 35, 40],
        # "audio_start": 0,
        # "audio_end": 40,
    }


    # ============================================================
    # Metrics
    # ============================================================
    def compute_ncc_nmse(img_true, img_pred):
        """
        img_true, img_pred: (H, W)

        returns:
            ncc
            nmse
            rel_l2
        """

        x = img_true.reshape(-1)
        y = img_pred.reshape(-1)

        # NCC
        x_center = x - np.mean(x)
        y_center = y - np.mean(y)

        ncc = np.sum(x_center * y_center) / (
                np.sqrt(np.sum(x_center ** 2))
                * np.sqrt(np.sum(y_center ** 2))
                + 1e-12
        )

        # NMSE
        nmse = np.sum((x - y) ** 2) / (
                np.sum(x ** 2) + 1e-12
        )

        # Relative L2
        rel_l2 = np.linalg.norm(img_true - img_pred) / (
                np.linalg.norm(img_true) + 1e-12
        )

        return float(ncc), float(nmse), float(rel_l2)


    # ============================================================
    # One evaluation interval
    # ============================================================
    def evaluate_interval(
            start_ind,
            end_ind,
            model,
            params,
            u,
            ut,
            u_max,
            ut_max,
            show_fig=False,
    ):

        init_ind = int(start_ind * 225)
        time_period = int(end_ind - start_ind)

        ut_init = ut[:, init_ind] * ut_max
        u_init = u[:, init_ind] * u_max

        idx_all = jnp.arange(model.x_all.shape[0])

        u_out = []

        for itr in range(time_period):

            Ar_pred = vmap(
                model.Ar_net,
                (None, 0, None, None),
            )(
                params,
                model.t_all,
                u_init / u_max,
                ut_init / ut_max,
            )

            ut_pred = vmap(
                model.ut_net,
                (None, 0, None, None, None),
            )(
                params,
                model.t_all,
                u_init / u_max,
                ut_init / ut_max,
                idx_all,
            )

            ut_pred = ut_pred.T

            u_pred = model.Ar_to_u(Ar_pred)

            if itr == 0:
                u_out.append(np.array(u_pred))
            else:
                u_out.append(np.array(u_pred[:, 1:]))

            u_init = u_pred[:, -1]
            ut_init = ut_pred[:, -1]

        u_out = np.concatenate(u_out, axis=-1)

        gt_end = init_ind + u_out.shape[-1]

        u_out_gt = (
                np.array(u[:, init_ind:gt_end])
                * u_max
        )


        # error = np.abs(u_out - u_out_gt)

        vmin = min(u_out.min(), u_out_gt.min())
        vmax = max(u_out.max(), u_out_gt.max())

        fig, ax = plt.subplots(figsize=(45, 4))

        # ---------------- Prediction ----------------
        im = ax.imshow(
            u_out,
            aspect="auto",
            origin="lower",
            cmap="jet",
            vmin=vmin,
            vmax=vmax,
        )

        cbar = fig.colorbar(im, ax=ax)
        cbar.ax.tick_params(labelsize=16)

        ax.set_xticks([])
        ax.set_yticks([])

        plt.tight_layout()

        save_dir = os.path.abspath(
            os.path.join(
                workdir,
                "ckpt_server",
                "augtrue",
                "eval_result",
            )
        )

        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(
            save_dir,
            f"single_no_multiscale_start{start_ind}_end{end_ind}_ds_ind{ds_ind_i}.png",
        )

        plt.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.show()
        print('')



        return

    # ============================================================
    # Run all evaluations
    # ============================================================
    # results = {
    #     "start1": eval_case["start1"],
    #     "end1": eval_case["end1"],
    #     "ncc1": [],
    #     "nmse1": [],
    #     "rel_l21": [],
    #     "start2": eval_case["start2"],
    #     "end2": eval_case["end2"],
    #     "ncc2": [],
    #     "nmse2": [],
    #     "rel_l22": [],
    # }

    # ------------------------------------------------------------
    # Cumulative windows
    # [0,1], [0,5], [0,10], ...
    # ------------------------------------------------------------
    for start_ind, end_ind in zip(
            eval_case["start1"],
            eval_case["end1"],
    ):
        evaluate_interval(
            start_ind=start_ind,
            end_ind=end_ind,
            model=model,
            params=params,
            u=u,
            ut=ut,
            u_max=u_max,
            ut_max=ut_max,
            show_fig=show_fig,
        )
        #
        # results["ncc1"].append(ncc)
        # results["nmse1"].append(nmse)
        # results["rel_l21"].append(rel_l2)

        # print(
        #     f"[{start_ind},{end_ind}] "
        #     f"NCC={ncc:.6f}, "
        #     f"NMSE={nmse:.6e}, "
        #     f"RelL2={rel_l2:.6e}"
        # )
