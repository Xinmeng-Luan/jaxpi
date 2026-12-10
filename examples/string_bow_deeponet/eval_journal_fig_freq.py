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
from utils import get_dataset
from scipy.io.wavfile import write
import sounddevice as sd
import librosa
import librosa.display

index = 7
file_names = {
    # "no physics": f"DeepONet_POD_Bow_multi_trunk-batch_ic20wei_schgrad_norm-Tfactor1_isphFalse-fFalseisrephFalse-"
    #               f"isArTrue-isuTrue-isicFalse-r18-trup20-dim64-is_mul_trTrue-is_augTrue-ds_ind{index}",
    "no POD": f"DeepONet_Bow-batch_ic20wei_schgrad_norm-Tfactor1_isphTrue-fFalseisrephFalse-isuTrue-isicFalse-"
              f"dim64-period20-ds_ind{index}-is_augTrue",
    # "no multi-scale": f"DeepONet_POD_Bow-batch_ic20wei_schgrad_norm-Tfactor1_isphTrue-fFalseisrephFalse-isArTrue-"
    #                   f"isuTrue-isicFalse-r18-trup20-dim64-is_mul_trFalse-is_augTrue-ds_ind{index}",
    # "PROMO": f"augtrue/DeepONet_POD_Bow_multi_trunk-batch_ic20wei_schgrad_norm-Tfactor1_isphTrue-fFalseisrephFalse-"
    #          f"isArTrue-isuTrue-isicFalse-r18-trup20-dim64-is_mul_trTrue-is_augTrue-ds_ind{index}",
}

def evaluate(config: ml_collections.ConfigDict, workdir: str):
    for ds_ind_i in [index]:  # 0,1,...,15
        print(f"Evaluating ds_ind={ds_ind_i}")

        for case, file_name in file_names.items():
            eval_single(config, workdir, ds_ind_i, case, file_name)



def eval_single(
        config: ml_collections.ConfigDict,
        workdir: str,
        ds_ind_i: int,
        case: str,
        file_name: str):
    is_physics = True
    show_fig = False

    # Get  dataset
    (u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
             kappa, c, xB, xB_idx, omega, L, t_all, x_all, Nt ,
             Tmax,  u, ut, fb, vb,
             fb_max, vb_max, a, sigma0, sigma1,
             utt,utxx,uxx,uxxxx )= get_dataset(config.T_factor,  [ds_ind_i])

    u_max = np.max(u)
    ut_max = np.max(ut)
    u = u/u_max
    ut = ut/ut_max

    times = 40
    ind = int(Nt*times)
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


    # Restore model
    # model = models.StringStiffLoss(config, u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
    #         a, kappa, c, fb, vb, xB, xB_idx, omega, L,
    #         x_all, u_max, ut_max, t_all, Tmax, umean, phi, Ar_max, phi_xx, sigma0, sigma1, phi_xxxx)
    model = models.StringStiffLoss(config, u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
            a, kappa, c, fb, vb, xB, omega, L, x_all, u_max, ut_max, t_all, sigma0, sigma1 ,
             Tmax)

    dir = (f'../string_bow_pod_deeponet/ckpt_server/')
    ckpt_path = os.path.abspath(os.path.join(workdir, dir, file_name,  "ckpt"))
    model.state = restore_checkpoint(model.state, ckpt_path,  200000)
    params = model.state.params


    # ============================================================
    # Evaluation cases
    # ============================================================
    # frame_alpha^beta
    eval_case = {
        "start1": [0] ,
        "end1": [ times],
        # "start2": [0, 5, 10, 15, 20, 25, 30, 35],
        # "end2": [5, 10, 15, 20, 25, 30, 35, 40],
        # "audio_start": 0,
        # "audio_end": 40,
    }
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

            u_pred = vmap(
                vmap(
                    model.u_net,
                    (None, 0, None, None, None),
                ),
                (None, None, 0, None, None),
            )(
                params,
                model.t_all,
                model.x_all,
                u_init / u_max,
                ut_init / ut_max,
            )

            ut_pred = vmap(
                vmap(
                    model.ut_t_x_fn,
                    (None, 0, None, None, None),
                ),
                (None, None, 0, None, None),
            )(
                params,
                model.t_all,
                model.x_all,
                u_init / u_max,
                ut_init / ut_max,
            )

            # ut_pred = ut_pred.T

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

        out_idx = int(round(0.77 * (u_out.shape[0] - 1)))
        audio_pred = u_out[out_idx, :]
        audio_pred = audio_pred / np.max(np.abs(audio_pred))

        audio_gt = u[:, init_ind:int(init_ind + u_out.shape[1])] * u_max
        audio_gt = audio_gt[out_idx, :]
        audio_gt = audio_gt / np.max(np.abs(audio_gt))

        # stft = librosa.stft(audio_gt, n_fft=1024, hop_length=256, window='hann')
        # # magnitude + phase (optional)
        # stft_mag = np.abs(stft)
        # stft_phase = np.angle(stft)
        # stft_db = librosa.amplitude_to_db(stft_mag, ref=np.max)
        # sr = 44100
        # plt.figure(figsize=(8, 4))
        # librosa.display.specshow(stft_db, sr=sr, hop_length=256, x_axis='time', y_axis='hz')
        # plt.colorbar(format='%+2.0f dB')
        # plt.title("STFT of audio_gt")
        # plt.tight_layout()
        # plt.show()
        def plot_stft(audio_gt, sr=44100, n_fft=1024, hop_length=256, window='hann', eval_case='gt'):
            """
            Compute and plot STFT magnitude (in dB) of an audio signal.

            Parameters
            ----------
            audio_gt : np.ndarray
                Input audio waveform
            sr : int
                Sampling rate
            n_fft : int
                FFT size
            hop_length : int
                Hop size
            window : str
                Window type
            title : str
                Plot title
            """

            # STFT
            stft = librosa.stft(audio_gt, n_fft=n_fft, hop_length=hop_length, window=window)

            # magnitude + phase
            stft_mag = np.abs(stft)
            stft_db = librosa.amplitude_to_db(stft_mag, ref=np.max)

            # plot
            plt.figure(figsize=(6, 6))
            librosa.display.specshow(
                stft_db,
                sr=sr,
                hop_length=hop_length,
                x_axis='time',
                y_axis='hz'
            )

            plt.xlabel(r"$t$ (s)", fontsize=20)
            plt.ylabel(r"Frequency (Hz)", fontsize=20)
            plt.tick_params(axis='both', which='major', labelsize=16)
            cbar = plt.colorbar(format='%+2.0f dB')
            cbar.ax.tick_params(labelsize=16)
            # plt.title(title)
            plt.tight_layout()

            file__ = "augtrue/eval_result"
            figure_name = f"stft_ind{index}_{case}_{eval_case}.pdf"
            save_path = os.path.join(dir, file__, figure_name)
            plt.savefig(
                save_path,
                dpi=300,
                bbox_inches="tight"
            )
            plt.show()

            return stft, stft_mag, stft_db

        # plot_stft(audio_gt, eval_case='gt')
        plot_stft(audio_pred, eval_case='pred')

        return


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
