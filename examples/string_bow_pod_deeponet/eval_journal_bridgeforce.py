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

is_physics = True
is_aug = True
is_pod = True #redo
is_multiscale = False #redo

def evaluate(config: ml_collections.ConfigDict, workdir: str):
    for ds_ind_i in [5]:  # 0,1,...,15 range(16)
        print(f"Evaluating ds_ind={ds_ind_i}")

        save_name = (f"eval_isph{is_physics}_isaug{is_aug}_"
                     f"ispod{is_pod}_ismultiscale{is_multiscale}_ds_ind{ds_ind_i}_woodhouse.pkl")
        eval_single(config, workdir, ds_ind_i, save_name)

def eval_single(
        config: ml_collections.ConfigDict,
        workdir: str,
        ds_ind_i: int,
        save_name: str
        ):

    show_fig = False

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

    nx = u.shape[0]
    dx = L / (nx - 1)
    ux = np.gradient(u, dx, axis=0, edge_order=2)
    rad = 4.25e-04 #data["radius"][0][0]#4.25e-04 * 2  # diamter [m]
    T = 43.9#data["T0"][0][0]#43.9# tension [N]
    E = 4.79e9#data["E"][0][0]#0
    I = 1/4 * jnp.pi * (rad)**4

    # Third spatial derivative
    uxxx = np.gradient(
        np.gradient(np.gradient(u, dx, axis=0, edge_order=2),
                    dx, axis=0, edge_order=2),
        dx, axis=0, edge_order=2
    )

    # Bridge force at x = 0
    out_idx = int(round(0.77 * (u.shape[0] - 1)))
    out_idx =-1
    F_bridge = T * ux[out_idx, :] - E * I * uxxx[out_idx, :]
    F_bridge =-F_bridge

    freq = 195.9980 #data["freq"][0][0]
    time_max = 1/freq *40
    time = np.linspace(0,time_max, u.shape[1])

    plt.figure(figsize=(20, 4))
    plt.plot(time[0:1000], F_bridge[0:1000]), plt.show()
    plt.figure(figsize=(20, 4))
    plt.plot(time[1000:2000], F_bridge[1000:2000]), plt.show()
    plt.figure(figsize=(20, 4))
    plt.plot(time[2000:3000], F_bridge[2000:3000]), plt.show()
    plt.figure(figsize=(20, 4))
    plt.plot(time[3000:4000], F_bridge[3000:4000]), plt.show()
    plt.figure(figsize=(20, 4))
    plt.plot(time[4000:5000], F_bridge[4000:5000]), plt.show()
    plt.figure(figsize=(20, 4))
    plt.plot(time[5000:6000], F_bridge[5000:6000]), plt.show()
    plt.figure(figsize=(20, 4))
    plt.plot(time[7000:8000], F_bridge[7000:8000]), plt.show()
    plt.figure(figsize=(20, 4))
    plt.plot(time[8000:9000], F_bridge[8000:9000]), plt.show()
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
        "start1": [0] * 9,
        "end1": [1, 5, 10, 15, 20, 25, 30, 35, 40],
        "start2": [0, 5, 10, 15, 20, 25, 30, 35],
        "end2": [5, 10, 15, 20, 25, 30, 35, 40],
        "audio_start": 0,
        "audio_end": 40,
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

        ncc, nmse, rel_l2 = compute_ncc_nmse(
            u_out_gt,
            u_out,
        )

        if show_fig:
            fig, axs = plt.subplots(
                1,
                2,
                figsize=(24, 5),
            )

            im0 = axs[0].imshow(
                u_out,
                aspect="auto",
                origin="lower",
                cmap="jet",
            )
            axs[0].set_title(
                f"Pred ({start_ind}-{end_ind})"
            )
            axs[0].set_xlabel("Time")
            axs[0].set_ylabel("Spatial")
            fig.colorbar(
                im0,
                ax=axs[0],
                label="Amplitude",
            )

            im1 = axs[1].imshow(
                u_out_gt,
                aspect="auto",
                origin="lower",
                cmap="jet",
            )
            axs[1].set_title("GT")
            axs[1].set_xlabel("Time")
            axs[1].set_ylabel("Spatial")
            fig.colorbar(
                im1,
                ax=axs[1],
                label="Amplitude",
            )

            plt.tight_layout()
            plt.show()

        if  start_ind == eval_case["audio_start"] and end_ind == eval_case["audio_end"]:
            out_idx = int(round(0.77 * (u_out.shape[0] - 1)))
            audio_pred = u_out[out_idx, :]
            audio_pred = audio_pred / np.max(np.abs(audio_pred))

            audio_gt = u[:, init_ind:int(init_ind + u_out.shape[1])] * u_max
            audio_gt = audio_gt[out_idx, :]
            audio_gt = audio_gt / np.max(np.abs(audio_gt))

            # sample rate
            fs = 44100  # change if your simulation uses another rate
            # save wav

            # 10 ms fade-out
            fade_ms = 10
            fade_samples = int(fs * fade_ms / 1000)

            fade = np.linspace(1, 0, fade_samples)

            audio_gt[-fade_samples:] *= fade
            audio_pred[-fade_samples:] *= fade

            save_dir = os.path.abspath(
                os.path.join(
                    workdir,
                    "ckpt_server",
                    "augtrue",
                    "eval_result",
                )
            )

            os.makedirs(save_dir, exist_ok=True)

            save_path1 = os.path.join(
                save_dir,
                f"audio_pred_eval_ds_woodhouse_ind{ds_ind_i}.wav"
            )

            save_path2 = os.path.join(
                save_dir,
                f"audio_gt_eval_ds_woodhouse_ind{ds_ind_i}.wav"
            )


            write(save_path1, fs, (audio_pred * 32767).astype(np.int16))
            write(save_path2, fs, (audio_gt * 32767).astype(np.int16))
            # # play sound
            # sd.play(audio, fs)
            # sd.wait()

        return ncc, nmse, rel_l2

    # ============================================================
    # Run all evaluations
    # ============================================================
    results = {
        "start1": eval_case["start1"],
        "end1": eval_case["end1"],
        "ncc1": [],
        "nmse1": [],
        "rel_l21": [],
        "start2": eval_case["start2"],
        "end2": eval_case["end2"],
        "ncc2": [],
        "nmse2": [],
        "rel_l22": [],
    }

    # ------------------------------------------------------------
    # Cumulative windows
    # [0,1], [0,5], [0,10], ...
    # ------------------------------------------------------------
    for start_ind, end_ind in zip(
            eval_case["start1"],
            eval_case["end1"],
    ):
        ncc, nmse, rel_l2 = evaluate_interval(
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

        results["ncc1"].append(ncc)
        results["nmse1"].append(nmse)
        results["rel_l21"].append(rel_l2)

        print(
            f"[{start_ind},{end_ind}] "
            f"NCC={ncc:.6f}, "
            f"NMSE={nmse:.6e}, "
            f"RelL2={rel_l2:.6e}"
        )

    # ------------------------------------------------------------
    # Consecutive windows
    # [0,5], [5,10], [10,15], ...
    # ------------------------------------------------------------
    for start_ind, end_ind in zip(
            eval_case["start2"],
            eval_case["end2"],
    ):
        ncc, nmse, rel_l2 = evaluate_interval(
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

        results["ncc2"].append(ncc)
        results["nmse2"].append(nmse)
        results["rel_l22"].append(rel_l2)

        print(
            f"[{start_ind},{end_ind}] "
            f"NCC={ncc:.6f}, "
            f"NMSE={nmse:.6e}, "
            f"RelL2={rel_l2:.6e}"
        )



    # ============================================================
    # Results dictionary
    # ============================================================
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
        save_name
    )

    with open(save_path, "wb") as f:
        pickle.dump(results, f)

    print(f"Results saved to:\n{save_path}")






