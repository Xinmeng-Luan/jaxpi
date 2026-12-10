from functools import partial
from jax import jacfwd
import jax.numpy as jnp
from jax import lax, jit, grad, vmap

from jaxpi.models import ForwardIVP
from jaxpi.evaluator import BaseEvaluator
from jaxpi.utils import ntk_fn, flatten_pytree

from matplotlib import pyplot as plt
import wandb
# normalized

# model = models.StringStiffLoss(config, u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
#                                t_all, x_all, gamma_prime, kappa_prime, sigma_0_prime, sigma_1_prime)
class StringStiffLoss(ForwardIVP):
    def __init__(self, config, u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
            a, kappa, c, FB, vB, xB, xB_idx,omega, L, x_all, u_max, ut_max, t_all, Tmax, umean, phi, Ar_max, phi_xx,
                 sigma0, sigma1, phi_xxxx):
        super().__init__(config)

        self.time_T = Tmax

        self.u_t_x0 = u_t_x0
        self.u_t_x1 = u_t_x1
        self.uxx_t_x0 = uxx_t_x0
        self.uxx_t_x1 = uxx_t_x1
        self.a = a
        self.kappa = kappa
        self.c =c
        self.FB = FB
        self.vB = vB
        self.xB = xB
        self.xB_idx = xB_idx
        self.omega = omega
        self.L = L
        self.u_max = u_max
        self.ut_max = ut_max
        self.x_all = x_all
        self.t_all = t_all
        self.t0 = 0.0
        self.x0 = 0.0
        self.x1 = 1.0
        self.N_x =jnp.size(x_all)
        self.umean = umean.squeeze()
        self.phi = phi
        self.phi = jnp.asarray(phi)
        self.Ar_max=Ar_max
        self.phi_xx=phi_xx
        self.phi_xxxx = phi_xxxx
        self.fb_inv_ind = self.config.r
        self.vb_inv_ind = self.config.r+1
        self.sigma0 =sigma0
        self.sigma1 = sigma1
        # self.u_pred = u_pred

        # TODO: Predictions over a grid
        self.r_pred_fn = vmap(self.r_net, (None, 0, None, None))
        self.u_pred_fn = vmap(self.Ar_net, (None, 0, None, None))



    def Ar_t_net(self, params, t, branch_u, branch_ut):
        Ar_t = jacfwd(self.Ar_net, argnums=1)(params, t, branch_u, branch_ut) / self.time_T

        return Ar_t

    def Ar_net(self, params, t, branch_u, branch_ut):
        t = jnp.expand_dims(t, axis=-1)

        A_r = self.state.apply_fn(params, t,  branch_u, branch_ut) #* self.u_max
        A_r = A_r * self.Ar_max
        return A_r


    def r_net(self, params,  t,  branch_u, branch_ut, idxs):
        Ar = self.Ar_net(params,  t, branch_u, branch_ut)
        Ar_t = (jacfwd(self.Ar_net, argnums=1)(params, t, branch_u, branch_ut) / self.time_T)
        Ar_tt = (jacfwd(jacfwd(self.Ar_net, argnums=1), argnums=1)(params, t, branch_u, branch_ut)
                 / (self.time_T ** 2))

        Ar_tt = Ar_tt.T
        # Ar_tt = Ar_tt * self.Ar_max
        utt = self.phi[idxs] @ Ar_tt
        utt = utt.T

        Ar = Ar.T
        # Ar = Ar * self.Ar_max
        uxx = self.phi_xx[idxs] @ Ar
        uxx = uxx.T

        uxxxx = self.phi_xxxx[idxs] @ Ar
        uxxxx = uxxxx.T

        Ar_t = Ar_t.T
        # Ar_t = Ar_t * self.Ar_max
        utxx = self.phi_xx[idxs] @ Ar_t
        utxx = utxx.T

        ut = self.phi[idxs] @ Ar_t
        ut = ut.T


        return ((utt -  (self.c**2)*  uxx + self.kappa**2 * uxxxx + 2*self.sigma0*ut - 2*self.sigma1*utxx)
                * (self.time_T ** 2))

    def r_f_net(self, params,  t,  branch_u, branch_ut, idxs):

        Ar = self.Ar_net(params, t, branch_u, branch_ut)
        Ar_t = jacfwd(self.Ar_net, argnums=1)(params, t, branch_u, branch_ut) / self.time_T
        Ar_tt = (jacfwd(jacfwd(self.Ar_net, argnums=1), argnums=1)(params, t, branch_u, branch_ut)
                 / (self.time_T ** 2))

        Ar_tt = Ar_tt.T
        utt = self.phi[idxs] @ Ar_tt
        utt = utt.T

        Ar_t = Ar_t.T
        ut = self.phi[idxs] @ Ar_t
        ut = ut.T

        Ar = Ar.T
        uxx = self.phi_xx[idxs] @ Ar
        uxx = uxx.T

        uxxxx = self.phi_xxxx[idxs] @ Ar
        uxxxx = uxxxx.T

        Ar_t = Ar_t.T
        # Ar_t = Ar_t * self.Ar_max
        utxx = self.phi_xx[idxs] @ Ar_t
        utxx = utxx.T

        eta = ut - self.vB
        return ((utt - (self.c ** 2) * uxx + self.kappa ** 2 * uxxxx + 2 * self.sigma0 * ut - 2 * self.sigma1 * utxx+
                 self.FB * jnp.sqrt(2 * self.a) * eta * jnp.exp(-self.a * eta ** 2 + 1 / 2))) * (self.time_T ** 2)


    def ut_net(self, params,  t,  branch_u, branch_ut, idxs):

        Ar_t = jacfwd(self.Ar_net, argnums=1)(params, t, branch_u, branch_ut) / self.time_T
        Ar_t = Ar_t.T
        ut = self.phi[idxs] @ Ar_t
        ut = ut.T

        return ut

    def utt_net(self, params,  t,  branch_u, branch_ut, idxs):

        Ar_tt = (jacfwd(jacfwd(self.Ar_net, argnums=1), argnums=1)(params, t, branch_u, branch_ut)
                 / (self.time_T ** 2))
        Ar_tt=Ar_tt.T
        utt = self.phi[idxs] @ Ar_tt
        utt = utt.T

        return utt


    @partial(jit, static_argnums=(0,))
    def res_and_w(self, params, batch_t, batch_branch_u, batch_branch_ut,idxs):
        # Sort temporal coordinates for computing temporal weights
        t_sorted = batch_t.sort()
        # Compute residuals over the full domain
        r_pred = vmap(self.r_net, (None, 0, None, None, None))(params, t_sorted, batch_branch_u, batch_branch_ut,idxs)
        # Split residuals into chunks
        r_pred = r_pred.reshape(self.num_chunks, -1)
        l = jnp.mean(r_pred**2, axis=1)
        # Compute temporal weights
        w = lax.stop_gradient(jnp.exp(-self.tol * (self.M @ l)))
        return l, w

    def Ar_to_u(self, Ar_slice):
        Ar_slice=Ar_slice.T
        u = self.phi @ Ar_slice  # (space_points,)
        u_pred = u + self.umean[:, None]  # add mean
        return u_pred

    def Ar_norm_to_Ar(self, Ar_slice):
        Ar_slice = Ar_slice * self.Ar_max

        return Ar_slice


    def Ar_t_to_u(self, Ar_t_slice):
        Ar_t_slice=Ar_t_slice.T
        ut = self.phi @ Ar_t_slice  # (space_points,)
        return ut

    @partial(jit, static_argnums=(0,))
    def losses(self, params, batch_branch_u, batch_branch_ut, batch_res_A_r_u, batch_res_ut):
        batch_res_A_r_u = vmap(self.Ar_norm_to_Ar, in_axes=0)(batch_res_A_r_u)
        idx_res = jnp.delete(jnp.arange(self.x_all.shape[0]), self.xB_idx)
        idx_all = jnp.arange(self.x_all.shape[0])

        if self.config.is_data_u:
            # Data loss
            Ar_pred = (vmap(vmap(self.Ar_net,  (None, 0, None, None)),(None, None, 0, 0))
                      (params, self.t_all, batch_branch_u, batch_branch_ut))

            u_pred = vmap(self.Ar_to_u, in_axes=0)(Ar_pred)
            u_gt = vmap(self.Ar_to_u, in_axes=0)(batch_res_A_r_u)
            data_u_loss = jnp.mean((u_pred - u_gt) ** 2)
            if self.config.is_data_Ar:
                data_Ar_loss = jnp.mean((Ar_pred - batch_res_A_r_u) ** 2, axis=(0, 1))

        if (not self.config.is_data_u) and self.config.is_data_Ar:
            Ar_pred = (vmap(vmap(self.Ar_net,  (None, 0, None, None)),(None, None, 0, 0))
                      (params, self.t_all, batch_branch_u, batch_branch_ut))
            data_Ar_loss = jnp.mean((Ar_pred - batch_res_A_r_u) ** 2, axis=(0, 1))
        if self.config.is_loss_gt_ut:
            ut_pred = (vmap(vmap(self.ut_net,  (None, 0, None, None, None)),(None, None, 0, 0, None))
                      (params, self.t_all, batch_branch_u, batch_branch_ut,idx_all))
            data_ut_loss = jnp.mean((ut_pred - batch_res_ut) ** 2)


        if self.config.is_physics:
            # Residual loss
            if self.config.weighting.use_causal == True:
                # raise NotImplementedError("Causal weighting is not implemented yet. Exiting...")
                l, w = self.res_and_w(params, self.t_all,  batch_branch_u, batch_branch_ut,idx_all)
                res_loss = jnp.mean(l * w)
            else:
                r_pred = (vmap(vmap(self.r_net, (None, 0, None, None, None)),(None, None, 0, 0, None))
                          (params, self.t_all, batch_branch_u, batch_branch_ut,idx_all))

                res_loss = jnp.mean((r_pred) ** 2)
            #Todo: batch_branch_u
            if self.config.is_physics_f:
                r_f_pred = (vmap(vmap(self.r_f_net, (None, 0, None, None, None)),(None, None, 0, 0, None))
                            (params, self.t_all,batch_branch_u, batch_branch_ut, self.xB_idx))
                res_f_loss = jnp.mean((r_f_pred) ** 2)

        if self.config.is_ic:
            # Initial condition loss
            Ar_pred_t0 =(vmap(self.Ar_net,(None, None, 0, 0))
                      (params, self.t0, batch_branch_u, batch_branch_ut))
            Ar_pred_t0=Ar_pred_t0[:, None, :]
            u_t0_x_pred = vmap(self.Ar_to_u, in_axes=0)(Ar_pred_t0)
            u_t0_x_pred =u_t0_x_pred.squeeze()

            Ar_t_pred_t0 =(vmap(self.Ar_t_net,(None, None, 0, 0))
                      (params, self.t0, batch_branch_u, batch_branch_ut))
            Ar_t_pred_t0=Ar_t_pred_t0[:, None, :]
            ut_t0_x_pred = vmap(self.Ar_t_to_u, in_axes=0)(Ar_t_pred_t0)
            ut_t0_x_pred =ut_t0_x_pred.squeeze()

            ics_loss1 = jnp.mean((u_t0_x_pred-batch_branch_u*self.u_max) ** 2)
            ics_loss2 = jnp.mean((ut_t0_x_pred-batch_branch_ut*self.ut_max) ** 2)


        loss_dict = {}
        if self.config.is_physics:
            loss_dict.update({
                "res": res_loss,
            })
            if self.config.is_physics_f:
                loss_dict.update({
                    "res_f": res_f_loss,
                })

        if self.config.is_data_Ar:
            loss_dict.update({
                **{f"data_Ar{i + 1}": data_Ar_loss[i] for i in range(self.config.r)},

            })
        if self.config.is_data_u:
            loss_dict.update({
                "data_u": data_u_loss
            })
        if self.config.is_loss_gt_ut:
            loss_dict.update({
                "data_ut": data_ut_loss
            })
        # if self.config.is_wst:
        #     loss_dict.update({
        #         "wst": wst_loss,
        #     })
        if self.config.is_ic:
            loss_dict.update({
                "ics1": ics_loss1, "ics2": ics_loss2,
            })


        return loss_dict

    @partial(jit, static_argnums=(0,))
    def compute_l2_error(self, params, u_test, branch_u_pred, branch_ut_pred):
        u_pred = self.u_pred_fn(params, self.t_all, branch_u_pred, branch_ut_pred)
        error = jnp.linalg.norm(u_pred - u_test) / jnp.linalg.norm(u_test)
        return error

class StringStiffEvaluator(BaseEvaluator):
    def __init__(self, config, model):
        super().__init__(config, model)

    def log_errors(self, params, batch_branch_u, batch_branch_ut, batch_res_A_r_u, batch_res_ut):

        l2_error = self.model.compute_l2_error(params, batch_branch_u, batch_branch_ut, batch_res_A_r_u, batch_res_ut)
        self.log_dict["l2_error"] = l2_error


    def log_preds(self, params, batch_branch_u, batch_branch_ut, batch_res_A_r_u, batch_res_ut):

        # select first batch data and visulaize
        A_r = (vmap(self.model.Ar_net,  (None, 0, None, None))
                  (params, self.model.t_all, batch_branch_u[0,:], batch_branch_ut[0,:]))
        A_r = A_r.T
        u = self.model.phi @ A_r
        u_pred = u + self.model.umean[:, None]
        u_pred=u_pred.T

        batch_res_A_r_u = vmap(self.model.Ar_norm_to_Ar, in_axes=0)(batch_res_A_r_u)
        A_r_exact=batch_res_A_r_u[0,:].T
        u_exact = self.model.phi @ A_r_exact
        u_exact= u_exact + self.model.umean[:, None]
        u_exact = u_exact.T

        fig0, axes = plt.subplots(self.config.arch.r, 1, figsize=(10, 50), sharex=True)

        for i in range(self.config.arch.r):
            axes[i].plot(self.model.t_all, A_r[i], label="Pred")
            axes[i].plot(self.model.t_all, A_r_exact[i], '--', label="Exact")
            axes[i].set_ylabel(f"Mode {i + 1}")
            axes[i].legend()

        axes[-1].set_xlabel("Time index")

        plt.tight_layout()
        self.log_dict["Ar"] = wandb.Image(fig0)
        plt.close(fig0)

        TT, XX = jnp.meshgrid(self.model.t_all * self.model.time_T, self.model.x_all* self.model.L, indexing="ij")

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
        self.log_dict["u_pred_vs_u_exact"] = wandb.Image(fig1)
        plt.close(fig1)

        # Compute temporal derivatives
        u_t_pred = jnp.gradient(u_pred, self.model.t_all * self.model.time_T, axis=0)
        u_t_exact = jnp.gradient(u_exact, self.model.t_all * self.model.time_T, axis=0)

        # # Flatten for scatter plot
        # u_t_pred_flat = u_t_pred.flatten()
        # u_t_exact_flat = u_t_exact.flatten()

        fig3, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Left: u_t_pred
        sc3 = axes[0].scatter(TT, XX, c=u_t_pred, cmap="jet", s=10)
        axes[0].set_xlabel("Time")
        axes[0].set_ylabel("Space")
        axes[0].set_title(r"$u_t$ pred")
        plt.colorbar(sc3, ax=axes[0], label=r"$u_t$ pred")

        # Right: u_t_exact
        sc4 = axes[1].scatter(TT, XX, c=u_t_exact, cmap="jet", s=10)
        axes[1].set_xlabel("Time")
        axes[1].set_ylabel("Space")
        axes[1].set_title(r"$u_t$ exact")
        plt.colorbar(sc4, ax=axes[1], label=r"$u_t$ exact")

        plt.tight_layout()
        self.log_dict["u_t_pred_vs_u_t_exact"] = wandb.Image(fig3)
        plt.close(fig3)


        # Create a separate figure for the last time sample comparison
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        x_plot = self.model.x_all * self.model.L
        u_pred_last = u_pred[-1, :]
        u_exact_last = u_exact[-1, :]

        ax2.plot(x_plot, u_pred_last, label="Predicted", linewidth=2)
        ax2.plot(x_plot, u_exact_last, "--", label="Ground Truth", linewidth=2)
        ax2.set_xlabel("Space [m]")
        ax2.set_ylabel("Displacement")
        ax2.set_title("Last Time Sample Comparison")
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()

        # Log as a separate figure to Weights & Biases
        self.log_dict["u_last_time_comparison"] = wandb.Image(fig2)

        plt.close(fig2)


    def __call__(self, state, batch_branch_u, batch_branch_ut, batch_res_A_r_u, batch_res_ut):
        self.log_dict = super().__call__(state, batch_branch_u, batch_branch_ut, batch_res_A_r_u, batch_res_ut)

        if self.config.weighting.use_causal:
            _, causal_weight = self.model.res_and_w(state.params, batch_branch_u, batch_branch_ut, batch_res_A_r_u, batch_res_ut)
            self.log_dict["cas_weight"] = causal_weight.min()

        if self.config.logging.log_preds:
            self.log_preds(state.params, batch_branch_u, batch_branch_ut, batch_res_A_r_u, batch_res_ut)


        return self.log_dict
