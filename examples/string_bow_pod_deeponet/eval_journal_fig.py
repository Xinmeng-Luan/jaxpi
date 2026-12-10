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
    for ds_ind_i in [5]: # 0,1,...,15range(16)
        print(f"Evaluating ds_ind={ds_ind_i}")
        eval_single(config, workdir, ds_ind_i)


def eval_single(
        config: ml_collections.ConfigDict,
        workdir: str,
        ds_ind_i: int,):
    is_physics = False
    show_fig = False
    plot_type = 'parallel'

    # Get  dataset
    (u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
             kappa, c, xB, xB_idx, omega, L, t_all, x_all, Nt ,
             Tmax, phi, A_r,  umean, Ar_max, phi_xx,
             u, ut, fb, vb, fb_max, vb_max, a, sigma0, sigma1, phi_xxxx,
             utt,utxx,uxx,uxxxx) = get_train_dataset(config.T_factor, config.r, [ds_ind_i], config.friction)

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

    dir = (f'ckpt_server/woodhouse/DeepONet_POD_Bow_multi_trunk-batch_ic20Tfactor1_isphTrue-fFalseisrephFalse-isArTrue-'
           f'isuTrue-isicFalse-isicFalse-isftFalse-iswstFalse-ft_st_itr290000-r18-trup20-dim64-loss_gt_utFalse-is_mul_'
           f'denseTrue-is_mul_trunkTrue-is_augTrue-woodhouse-ds_ind{ds_ind_i}')
    ckpt_path = os.path.abspath(os.path.join(workdir, dir, "ckpt"))
    model.state = restore_checkpoint(model.state, ckpt_path,  200000)
    params = model.state.params



    # ============================================================
    # Evaluation cases
    # ============================================================
    # frame_alpha^beta
    eval_case = {
        "start1": [0] , #frame index alpha = +1
        "end1": [ 40],
        "start2": [0, 5, 10, 15, 20, 25, 30, 35],
        "end2": [5, 10, 15, 20, 25, 30, 35, 40],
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



        # # Pointwise absolute error
        # error = np.abs(u_out - u_out_gt)
        #
        # # Shared color scale for fair comparison
        # vmin = min(u_out.min(), u_out_gt.min())
        # vmax = max(u_out.max(), u_out_gt.max())
        #
        # fig, axs = plt.subplots(1, 3, figsize=(45, 4))  # 3 × (15,6)
        #
        # # ---------------- Prediction ----------------
        # im0 = axs[0].imshow(
        #     u_out,
        #     aspect="auto",
        #     origin="lower",
        #     cmap="jet",
        #     vmin=vmin,
        #     vmax=vmax,
        # )
        # cbar0 = fig.colorbar(im0, ax=axs[0])
        # cbar0.ax.tick_params(labelsize=16)
        # # cbar0.set_label("Amplitude", fontsize=18)
        #
        #
        # axs[0].set_xticks([])
        # axs[0].set_yticks([])
        #
        # # ---------------- Ground Truth ----------------
        # im1 = axs[1].imshow(
        #     u_out_gt,
        #     aspect="auto",
        #     origin="lower",
        #     cmap="jet",
        #     vmin=vmin,
        #     vmax=vmax,
        # )
        # cbar1 = fig.colorbar(im1, ax=axs[1])
        # cbar1.ax.tick_params(labelsize=16)
        # # cbar1.set_label("Amplitude", fontsize=18)
        #
        #
        # axs[1].set_xticks([])
        # axs[1].set_yticks([])
        #
        # # ---------------- Absolute Error ----------------
        # im2 = axs[2].imshow(
        #     error,
        #     aspect="auto",
        #     origin="lower",
        #     cmap="jet",
        # )
        # cbar2 = fig.colorbar(im2, ax=axs[2])
        # cbar2.ax.tick_params(labelsize=16)
        #
        # axs[2].set_xticks([])
        # axs[2].set_yticks([])
        # # cbar2.set_label("Amplitude", fontsize=18)
        # plt.tight_layout()
        #
        # save_dir = os.path.abspath(
        #     os.path.join(
        #         workdir,
        #         "ckpt_server",
        #         "augtrue",
        #         "eval_result",
        #     )
        # )
        #
        # os.makedirs(save_dir, exist_ok=True)
        # save_path = os.path.join(
        #     save_dir,
        #     f"start{start_ind}_end{end_ind}_isph{is_physics}_ds_ind{ds_ind_i}.pdf"
        # )
        # plt.savefig(save_path, bbox_inches="tight", dpi=300)
        # plt.show()

        error = np.abs(u_out - u_out_gt)

        # vmin = min(u_out.min(), u_out_gt.min())
        # vmax = max(u_out.max(), u_out_gt.max())
        vmin = u_out_gt.min()
        vmax = u_out_gt.max()

        if plot_type == 'parallel':


            fig, axs = plt.subplots(1, 3, figsize=(42, 6))

            n_frames = time_period
            dt = model.time_T*1e3
            total_time = model.time_T * (n_frames)*1e3

            cbar_labels = [r"$u$ [m]", r"$u$ [m]", "Error [m]"]

            # Each image spans x = [0, total_time] and y = [0, model.L]
            extent = [0, total_time, 0, model.L]

            images = [
                axs[0].imshow(
                    u_out,
                    aspect="auto",
                    origin="lower",
                    extent=extent,
                    cmap="jet",
                    vmin=vmin,
                    vmax=vmax,
                ),
                axs[1].imshow(
                    u_out_gt,
                    aspect="auto",
                    origin="lower",
                    extent=extent,
                    cmap="jet",
                    vmin=vmin,
                    vmax=vmax,
                ),
                axs[2].imshow(
                    error,
                    aspect="auto",
                    origin="lower",
                    extent=extent,
                    cmap="jet",
                ),
            ]

            for ax, im, cbar_label in zip(axs, images, cbar_labels):
                # Spatial axis
                ax.set_ylim(0, model.L)
                ax.set_yticks(np.linspace(0, model.L, 5))
                ax.set_ylabel(r"$x$ [m]", fontsize=40, labelpad=8)
                ax.tick_params(axis="y", labelsize=35)

                # Top axis: time in seconds
                time_ticks = np.linspace(0, total_time, 6)
                ax.set_xticks(time_ticks)
                ax.set_xticklabels([f"{t:.1f}" for t in time_ticks])
                ax.xaxis.tick_top()
                ax.xaxis.set_label_position("top")
                ax.set_xlabel("Time [ms]", fontsize=40, labelpad=12)
                ax.tick_params(
                    axis="x",
                    top=True,
                    labeltop=True,
                    bottom=False,
                    labelbottom=False,
                    labelsize=35,
                )

                # Bottom axis: frame index (first frame is index 0)
                secax = ax.secondary_xaxis(
                    "bottom",
                    functions=(
                        lambda t: t / dt,
                        lambda frame: frame * dt,
                    ),
                )
                # secax.set_xticks(np.arange(1, n_frames+1, 1))
                ticks = np.arange(1, n_frames + 1)
                secax.set_xticks(ticks - 0.5)
                secax.set_xticklabels(ticks)
                secax.set_xlabel("Frame index", fontsize=40, labelpad=12)
                secax.tick_params(axis="x", labelsize=35)

                # Colorbar
                cbar = fig.colorbar(im, ax=ax, shrink=0.7)
                cbar.set_label(cbar_label, fontsize=40, labelpad=10)
                cbar.ax.tick_params(labelsize=35)
                cbar.ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
                offset_text = cbar.ax.yaxis.get_offset_text()
                offset_text.set_size(30)
                offset_text.set_x(8.0)
            plt.tight_layout()

            save_dir = os.path.abspath(
                os.path.join(workdir, "ckpt_server", "augtrue", "eval_result")
            )
            os.makedirs(save_dir, exist_ok=True)

            save_path = os.path.join(
                save_dir,
                f"start{start_ind}_end{end_ind}_isph{is_physics}_ds_ind{ds_ind_i}.pdf",
            )

            # Save before show
            plt.savefig(save_path, bbox_inches="tight", dpi=300)
            plt.show()

            print('')

        elif plot_type == 'vertical':

            fig, axs = plt.subplots(3, 1, figsize=(40, 15))

            n_frames = itr+1
            total_time = model.time_T * (n_frames )

            time_extent = [0, total_time, 0, model.L]
            frame_extent = [1, n_frames+1, 0, model.L]

            data_list = [u_out, u_out_gt, error]
            panel_labels = ["PROMO", "FDTD", "Error"]
            cbar_labels = [r"$u$ [m]", r"$u$ [m]", "Error [m]"]

            for i, (ax, data, panel_label, cbar_label) in enumerate(
                    zip(axs, data_list, panel_labels, cbar_labels)
            ):
                extent = frame_extent if i == 2 else time_extent

                im = ax.imshow(
                    data,
                    aspect="auto",
                    origin="lower",
                    extent=extent,
                    cmap="jet",
                    vmin=vmin if i < 2 else None,
                    vmax=vmax if i < 2 else None,
                )

                # Colorbar: keep it close to each plot
                cbar = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
                cbar.set_label(cbar_label, fontsize=40, labelpad=8)
                cbar.ax.tick_params(labelsize=40)

                # Spatial axis
                ax.set_ylim(0, model.L)
                ax.set_yticks(np.linspace(0, model.L, 5))
                ax.set_ylabel(r"$x$ [m]", fontsize=40, labelpad=6)
                ax.tick_params(axis="y", labelsize=40)

                # Vertical panel label, closer to the image
                ax.text(
                    -0.07, 0.5, panel_label,
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=40,
                )

                if i == 0:
                    # PROMO: time axis at the top
                    ax.set_xlim(0, total_time)
                    ax.set_xticks(np.linspace(0, total_time, 5))
                    ax.xaxis.tick_top()
                    ax.xaxis.set_label_position("top")
                    ax.set_xlabel("Time [s]", fontsize=40, labelpad=8)
                    ax.tick_params(
                        axis="x",
                        labelsize=40,
                        top=True,
                        labeltop=True,
                        bottom=False,
                        labelbottom=False,
                    )

                elif i == 1:
                    # FDTD: hide x-axis ticks and labels
                    ax.tick_params(
                        axis="x",
                        bottom=False,
                        top=False,
                        labelbottom=False,
                        labeltop=False,
                    )

                else:
                    # Error: frame index on the x-axis
                    # ax.set_xlim(0, n_frames)
                    # ax.set_xticks(np.linspace(0, n_frames+1, 20, dtype=int))
                    # ax.set_xticks(np.arange(0, n_frames+1, 2))
                    ticks = np.arange(1, n_frames+1, 2)
                    ax.set_xticks(ticks + 0.5)
                    ax.set_xticklabels(ticks)
                    ax.set_xlabel("Frame index", fontsize=40, labelpad=8)
                    ax.tick_params(axis="x", labelsize=40)

            # Compact layout with minimal vertical gaps
            fig.subplots_adjust(
                left=0.08,
                right=0.91,
                top=0.90,
                bottom=0.10,
                hspace=0.1,
            )

            save_dir = os.path.abspath(
                os.path.join(workdir, "ckpt_server", "augtrue", "eval_result")
            )
            os.makedirs(save_dir, exist_ok=True)

            save_path = os.path.join(
                save_dir,
                f"start{start_ind}_end{end_ind}_isph{is_physics}_ds_ind{ds_ind_i}.png"
            )

            plt.savefig(save_path, dpi=300)
            plt.show()

        elif plot_type == 'diff':

            fig, ax = plt.subplots(1, 1, figsize=(40, 7))

            n_frames = time_period
            dt = model.time_T
            total_time = model.time_T * (n_frames)


            im = ax.imshow(
                u_out,
                aspect="auto",
                origin="lower",
                extent=[0, total_time, 0, model.L],
                cmap="jet",
                vmin=vmin,
                vmax=vmax,
            )

            # Colorbar
            cbar = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
            cbar.set_label(r"$u$ [m]", fontsize=40, labelpad=8)
            cbar.ax.tick_params(labelsize=35)

            # Spatial axis
            ax.set_ylim(0, model.L)
            ax.set_yticks(np.linspace(0, model.L, 5))
            ax.set_ylabel(r"$x$ [m]", fontsize=40, labelpad=6)
            ax.tick_params(axis="y", labelsize=35)

            # Top axis: time in seconds
            time_ticks = np.linspace(0, total_time, 5)
            ax.set_xlim(0, total_time)
            ax.set_xticks(time_ticks)
            ax.set_xticklabels([f"{t:.2f}" for t in time_ticks])
            ax.xaxis.tick_top()
            ax.xaxis.set_label_position("top")
            ax.set_xlabel("Time [s]", fontsize=40, labelpad=12)
            ax.tick_params(
                axis="x",
                labelsize=35,
                top=True,
                labeltop=True,
                bottom=False,
                labelbottom=False,
            )

            # Bottom axis: frame index (starting from 1)
            secax = ax.secondary_xaxis(
                "bottom",
                functions=(
                    lambda t: t / dt,
                    lambda frame: frame * dt,
                ),
            )

            frame_ticks = np.arange(1, n_frames + 1, 2)
            secax.set_xticks(frame_ticks - 0.5)
            secax.set_xticklabels(frame_ticks)
            secax.set_xlabel("Frame index", fontsize=40, labelpad=12)
            secax.tick_params(axis="x", labelsize=35)

            # Panel label
            ax.text(
                -0.07, 0.5, "No Multi-scale",
                transform=ax.transAxes,
                rotation=90,
                va="center",
                ha="center",
                fontsize=40,
            )

            # Layout
            fig.subplots_adjust(
                left=0.08,
                right=0.91,
                top=0.82,
                bottom=0.18,
            )

            # Save figure
            save_dir = os.path.abspath(
                os.path.join(workdir, "ckpt_server", "augtrue", "eval_result")
            )
            os.makedirs(save_dir, exist_ok=True)

            save_path = os.path.join(
                save_dir,
                f"promo_nomultiscale_start{start_ind}_end{end_ind}_isph{is_physics}_ds_ind{ds_ind_i}.png"
            )

            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.show()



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
            eval_case["start2"],
            eval_case["end2"],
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
