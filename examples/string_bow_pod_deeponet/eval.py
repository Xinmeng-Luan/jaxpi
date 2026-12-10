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

def evaluate(config: ml_collections.ConfigDict, workdir: str):


    is_physics = True
    # Get  dataset
    (u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
             kappa, c, xB, xB_idx, omega, L, t_all, x_all, Nt ,
             Tmax, phi, A_r,  umean, Ar_max, phi_xx,
             u, ut, fb, vb, fb_max, vb_max, a, sigma0, sigma1, phi_xxxx,
             utt,utxx,uxx,uxxxx) = get_train_dataset(config.T_factor, config.r, [config.ds_ind_i])

    u_max = np.max(u)
    ut_max = np.max(ut)
    u = u/u_max
    ut = ut/ut_max

    ind = int(Nt*config.truncate_period)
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

    # dir = (f'ckpt_server/DeepONet_POD_Bow_multi_trunk-batch_ic20wei_schgrad_norm-Tfactor1_'
    #        f'isph{is_physics}-fFalseisrephFalse-isArTrue-isuTrue-isicFalse-isftFalse-'
    #        f'iswstFalse-ft_st_itr290000-r18-trup20-dim64-loss_gt_'
    #        f'utFalse-is_mul_denseTrue-is_enc_cnnFalse-ds_ind{config.ds_ind_i}')
    dir = (f'ckpt_server/augtrue/DeepONet_POD_Bow_multi_trunk-batch_ic20wei_schgrad_norm-Tfactor1_'
           f'isphTrue-fFalseisrephFalse-isArTrue-isuTrue-isicFalse-r18-trup20-dim64'
           f'-is_mul_trTrue-is_augTrue-ds_ind{config.ds_ind_i}')
    ckpt_path = os.path.abspath(os.path.join(workdir, dir, "ckpt"))
    # ckpt_path = os.path.join(workdir, config.wandb.name, "ckpt")
    model.state = restore_checkpoint(model.state, ckpt_path,  200000)
    params = model.state.params

    test_first = False
    test_random = False
    test_long_series = True
    if test_first:
        branch_sampler = iter(PreDataSamplerPOD(A_r, u, ut, Nt,
                                                batch_size=config.batch_size_ic))  # config.batch_size_ic
        batch_branch_u, batch_branch_ut, batch_res_A_r_u = next(branch_sampler)
        # batch_res_A_r_u = batch_res_A_r_u[None,:]
        # batch_branch_u = batch_branch_u[None, :]
        # batch_branch_ut = batch_branch_ut[None, :]


        indx = 4
        u_zero = jnp.zeros_like(batch_branch_u[indx, :])
        ut_zero = jnp.zeros_like(batch_branch_ut[indx, :])
        # select first batch data and visulaize
        A_r_pred = (vmap(model.Ar_net, (None, 0, None, None))
               (params, model.t_all, u_zero, ut_zero))
        u_pred = model.Ar_to_u(A_r_pred)

        A_r_ =A_r.T[:225,:]
        A_r_ori = model.Ar_norm_to_Ar(A_r_)


        # A_r = A_r.T
        # u = model.phi @ A_r
        # u_pred = u + model.umean[:, None]
        # u_pred = u_pred.T

        # batch_res_A_r_u = vmap(model.Ar_norm_to_Ar, in_axes=0)(batch_res_A_r_u)
        # A_r_exact = batch_res_A_r_u[indx, :].T
        # u_exact = model.phi @ A_r_exact
        # u_exact = u_exact + model.umean[:, None]
        # u_exact = u_exact.T
        #
        fig0, axes = plt.subplots(config.arch.r, 1, figsize=(10, 50), sharex=True)

        for i in range(config.arch.r):
            axes[i].plot(model.t_all, A_r_pred[:,i], label="Pred")
            axes[i].plot(model.t_all, A_r_ori[:,i], '--', label="Exact")
            axes[i].set_ylabel(f"Mode {i + 1}")
            axes[i].legend()

        axes[-1].set_xlabel("Time index")

        plt.tight_layout()
        plt.show()


        fig1, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Left: u_pred
        sc1 = axes[0].imshow(u_pred, cmap="jet", aspect='auto')
        axes[0].set_xlabel("Time")
        axes[0].set_ylabel("Space")
        axes[0].set_title("u_pred")
        fig1.colorbar(sc1, ax=axes[0], label="u_pred")

        # Right: u_exact
        sc2 = axes[1].imshow(u[:, :225]*u_max, cmap="jet", aspect='auto')
        axes[1].set_xlabel("Time")
        axes[1].set_ylabel("Space")
        axes[1].set_title("u_exact")
        fig1.colorbar(sc2, ax=axes[1], label="u_exact")

        plt.tight_layout()
        plt.show()

        print('')





    if test_random:
        branch_sampler = iter(PreDataSamplerPOD(A_r, u, ut, Nt,
                                                      batch_size=config.batch_size_ic))  # config.batch_size_ic
        batch_branch_u, batch_branch_ut, batch_res_A_r_u = next(branch_sampler)
        # batch_res_A_r_u = batch_res_A_r_u[None,:]
        # batch_branch_u = batch_branch_u[None, :]
        # batch_branch_ut = batch_branch_ut[None, :]

        indx = 3
        # select first batch data and visulaize
        A_r = (vmap(model.Ar_net,  (None, 0, None, None))
                  (params, model.t_all, batch_branch_u[indx,:], batch_branch_ut[indx,:]))
        A_r = A_r.T
        u = model.phi @ A_r
        u_pred = u + model.umean[:, None]
        u_pred=u_pred.T

        batch_res_A_r_u = vmap(model.Ar_norm_to_Ar, in_axes=0)(batch_res_A_r_u)
        A_r_exact=batch_res_A_r_u[indx,:].T
        u_exact = model.phi @ A_r_exact
        u_exact= u_exact + model.umean[:, None]
        u_exact = u_exact.T

        fig0, axes = plt.subplots(config.arch.r, 1, figsize=(10, 50), sharex=True)

        for i in range(config.arch.r):
            axes[i].plot(model.t_all, A_r[i], label="Pred")
            axes[i].plot(model.t_all, A_r_exact[i], '--', label="Exact")
            axes[i].set_ylabel(f"Mode {i + 1}")
            axes[i].legend()

        axes[-1].set_xlabel("Time index")

        plt.tight_layout()
        plt.show()
        # self.log_dict["Ar"] = wandb.Image(fig0)
        # plt.close(fig0)

        TT, XX = jnp.meshgrid(model.t_all * model.time_T, model.x_all * model.L, indexing="ij")

        fig1, axes = plt.subplots(1, 2, figsize=(12, 4))  # 1 row, 2 columns
        # Left: u_pred
        sc1 = axes[0].scatter(TT, XX, c=u_pred, cmap="jet", s=10)
        axes[0].set_xlabel("Time")
        axes[0].set_ylabel("Space")
        axes[0].set_title("u_pred")
        plt.colorbar(sc1, ax=axes[0], label="u_pred")

        # Right: u_exact
        sc2 = axes[1].scatter(TT, XX, c=u_exact, cmap="jet", s=10)
        axes[1].set_xlabel("Time")
        axes[1].set_ylabel("Space")
        axes[1].set_title("u_exact")
        plt.colorbar(sc2, ax=axes[1], label="u_exact")

        plt.tight_layout()
        plt.show()

        # self.log_dict["u_pred_vs_u_exact"] = wandb.Image(fig1)
        # plt.close(fig1)

    # ---------------------
    # # Restore model
    # model = models.StringStiffLoss(config, u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
    #          kappa, c, xB, xB_idx, omega, L,
    #         x_all, u_max, ut_max, t_all, Tmax, umean, phi, Ar_max, fb_max, vb_max, phi_xx, a)
    #
    # # ckpt_path = os.path.join(workdir, "ckpt", config.wandb.name)
    # dir = 'DeepONet_POD_Bow_Fb_Vb-embt-(1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9)-batch_size_ic50weighting_schemegrad_norm-T_factor1_E0_isphysicsFalse-isdataTrue-isicFalse-r18-is_u_is_ArTrue-issigma0'
    # ckpt_path = os.path.abspath(os.path.join(workdir, dir, "ckpt"))
    # # ckpt_path = os.path.join(workdir, config.wandb.name, "ckpt")
    # model.state = restore_checkpoint(model.state, ckpt_path,  100000)
    # params = model.state.params

    if test_long_series:

        start_ind = 0
        init_ind = int(start_ind*225)  # 0: from start 225*6
        # A_r_init = A_r[:, :, init_ind]
        # ut_init = jnp.zeros((fb.shape[0], umean.shape[0])) 10,83
        ut_init = ut[:, init_ind] *ut_max
        u_init = u[:,  init_ind]*u_max
        u_out = []
        # A_r_init = A_r_init / Ar_max[None, :]

        idx_all = jnp.arange(model.x_all.shape[0])
        time_period = 20
        for itr in range(time_period):
            # u_init: 727, , ut_init: 727,
            Ar_pred = (vmap(model.Ar_net, (None, 0, None, None))
                        (params, model.t_all, u_init / u_max, ut_init / ut_max))
            ut_pred = (vmap(model.ut_net, (None, 0, None, None,None))
                        (params, model.t_all, u_init / u_max, ut_init / ut_max, idx_all))
            ut_pred = ut_pred.T
            u_pred = model.Ar_to_u(Ar_pred)

            # u_out.append(u_pred[:, :, 0:-1])
            if itr == 0:
                u_out.append(u_pred)
            else:
                u_out.append(u_pred[ :, 1:])
            # A_r_init = Ar_pred[:, -1, :]
            u_init = u_pred[ :, -1]
            ut_init = ut_pred[ :, -1]


            # Ground-truth initial condition for the next segment
            next_idx = 225 * (itr + 1)-1

            # u_init_gt = u[ :, next_idx]
            # ut_init_gt = ut[ :, next_idx]



            # # ---- Compare displacement ----
            # plt.figure(figsize=(10, 4))
            # plt.plot(u_init, label='u_init (Pred)')
            # plt.plot(u_init_gt, '--', label='u_init_gt (GT)')
            # plt.xlabel('Spatial index')
            # plt.ylabel('Displacement')
            # plt.title(f'Displacement at segment boundary, itr = {itr}')
            # plt.legend()
            # plt.grid(True)
            #
            # # ---- Compare velocity ----
            # plt.figure(figsize=(10, 4))
            # plt.plot(ut_init, label='ut_init (Pred)')
            # plt.plot(ut_init_gt, '--', label='ut_init_gt (GT)')
            # plt.xlabel('Spatial index')
            # plt.ylabel('Velocity')
            # plt.title(f'Velocity at segment boundary, itr = {itr}')
            # plt.legend()
            # plt.grid(True)
            #
            # plt.show()

            # u_init = u_init_gt
            # ut_init = ut_init_gt

        u_out = np.concatenate(u_out, axis=-1)
        u_out_gt = u[ :, init_ind:int(init_ind + u_out.shape[1])]*u_max
        fig, axs = plt.subplots(1, 2, figsize=(24, 5))  # 1 row, 2 columns

        # Predicted u_out
        im0 = axs[0].imshow(u_out, aspect='auto', origin='lower', cmap='jet')
        axs[0].set_title(f'Pred')
        axs[0].set_xlabel('Time')
        axs[0].set_ylabel('Spatial')
        fig.colorbar(im0, ax=axs[0], label='Amplitude')

        # Reference u
        im1 = axs[1].imshow(u_out_gt, aspect='auto', origin='lower',
                            cmap='jet')
        axs[1].set_title('Gt')
        axs[1].set_xlabel('Time')
        axs[1].set_ylabel('Spatial')
        fig.colorbar(im1, ax=axs[1], label='Amplitude')

        plt.tight_layout()
        plt.show()

        def compute_ncc_nmse(img_true, img_pred):
            """
            img1, img2: (H, W)

            returns:
                ncc: normalized cross-correlation
                nmse: normalized mean squared error
            """

            # flatten
            x = img_true.reshape(-1)
            y = img_pred.reshape(-1)

            # ---------- NCC ----------
            x_center = x - np.mean(x)
            y_center = y - np.mean(y)

            ncc = np.sum(x_center * y_center) / (
                    np.sqrt(np.sum(x_center ** 2)) *
                    np.sqrt(np.sum(y_center ** 2)) +
                    1e-12
            )

            # ---------- NMSE ----------
            nmse = np.sum((x - y) ** 2) / (
                    np.sum(x ** 2) + 1e-12
            )

            rel_l2 = np.linalg.norm(img_true - img_pred) / (
                    np.linalg.norm(img_true) + 1e-12
            )

            return ncc, nmse, rel_l2

        ncc, nmse, rel_l2 = compute_ncc_nmse(u_out_gt, u_out)
        print(f"ncc:{ncc}")
        print(f"nmse:{nmse}")
        print(f"rel_l2:{rel_l2}")
        # out_idx = int(round(0.77 * (u_out.shape[0] - 1)))
        # audio_pred = u_out[out_idx,:]
        # audio_pred = audio_pred / np.max(np.abs(audio_pred))
        #
        # audio_gt = u[ :, init_ind:int(init_ind + u_out.shape[1])]*u_max
        # audio_gt = audio_gt[out_idx, :]
        # audio_gt = audio_gt / np.max(np.abs(audio_gt))
        #
        # # sample rate
        # fs = 44100   # change if your simulation uses another rate
        # # save wav
        #
        # # 10 ms fade-out
        # fade_ms = 10
        # fade_samples = int(fs * fade_ms / 1000)
        #
        # fade = np.linspace(1, 0, fade_samples)
        #
        # audio_gt[-fade_samples:] *= fade
        # audio_pred[-fade_samples:] *= fade
        #
        # write(f"audio/pred_string_{config.ds_ind_i}_init_ind{init_ind}_time_period{time_period}.wav", fs, (audio_pred * 32767).astype(np.int16))
        # write(f"audio/gt_string_{config.ds_ind_i}_init_ind{init_ind}_time_period{time_period}.wav", fs, (audio_gt * 32767).astype(np.int16))
        # # # play sound
        # # sd.play(audio, fs)
        # # sd.wait()
        #
