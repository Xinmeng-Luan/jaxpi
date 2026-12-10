from functools import partial

import jax.numpy as jnp
from jax import lax, jit, grad, vmap

from jaxpi.models import ForwardIVP
from jaxpi.evaluator import BaseEvaluator
from jaxpi.utils import ntk_fn, flatten_pytree

from matplotlib import pyplot as plt
import wandb


class StringStiffLoss(ForwardIVP):
    def __init__(self, config, u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
            a, kappa, c, FB, vB, xB, omega, L, x_all, u_max, ut_max, t_all, sigma0, sigma1,
             Tmax):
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
        self.sigma0 =sigma0
        self.sigma1 = sigma1

        self.r_pred_fn = vmap(vmap(self.r_net, (None, None, 0, None, None)), (None, 0, None, None, None))
        self.u_pred_fn = vmap(vmap(self.u_net, (None, None, 0, None, None)), (None, 0, None, None, None))



    def u_net(self, params, t, x, branch_u, branch_ut):

        t = jnp.expand_dims(t, axis=-1)
        x = jnp.expand_dims(x, axis=-1)
        u = self.state.apply_fn(params, t, x, branch_u, branch_ut) * self.u_max

        return u


    def r_net(self, params, t, x, branch_u, branch_ut):
        ut = grad(self.u_net, argnums=1)(params, t, x, branch_u, branch_ut) / self.time_T
        utt = grad(grad(self.u_net, argnums=1), argnums=1)(params, t, x, branch_u, branch_ut) / self.time_T ** 2
        uxx = grad(grad(self.u_net, argnums=2), argnums=2)(params, t, x, branch_u, branch_ut) / self.L ** 2
        utxx = grad(grad(grad(self.u_net, argnums=2), argnums=2), argnums=1)(
            params, t, x, branch_u, branch_ut
        ) / (self.time_T * self.L ** 2)
        uxxxx = grad(grad(grad(grad(self.u_net, argnums=2), argnums=2), argnums=2), argnums=2)(
            params, t, x, branch_u, branch_ut
        ) / self.L ** 4

        return (
                utt
                - self.c ** 2 * uxx
                + self.kappa ** 2 * uxxxx
                + 2 * self.sigma0 * ut
                - 2 * self.sigma1 * utxx
        ) * self.time_T ** 2

    def r_f_net(self, params, t, x, branch_u, branch_ut):
        ut = grad(self.u_net, argnums=1)(params, t, x, branch_u, branch_ut) / self.time_T
        utt = grad(grad(self.u_net, argnums=1), argnums=1)(params, t, x, branch_u, branch_ut) / self.time_T ** 2
        uxx = grad(grad(self.u_net, argnums=2), argnums=2)(params, t, x, branch_u, branch_ut) / self.L ** 2
        utxx = grad(grad(grad(self.u_net, argnums=2), argnums=2), argnums=1)(
            params, t, x, branch_u, branch_ut
        ) / (self.time_T * self.L ** 2)
        uxxxx = grad(grad(grad(grad(self.u_net, argnums=2), argnums=2), argnums=2), argnums=2)(
            params, t, x, branch_u, branch_ut
        ) / self.L ** 4

        eta = ut - self.vB

        return ((utt - (self.c ** 2) * uxx + self.kappa ** 2 * uxxxx + 2 * self.sigma0 * ut - 2 * self.sigma1 * utxx+
                 self.FB * jnp.sqrt(2 * self.a) * eta * jnp.exp(-self.a * eta ** 2 + 1 / 2))) * (self.time_T ** 2)

    def ut_t_x_fn(self, params, t, x, branch_u, branch_ut):
        return grad(self.u_net, argnums=1)(params, t, x, branch_u, branch_ut)# / (self.config.time_T)

    def uxx_t_x_fn(self, params, t, x, branch_u, branch_ut):
        return grad(grad(self.u_net, argnums=2), argnums=2)(params, t, x, branch_u, branch_ut)



    @partial(jit, static_argnums=(0,))
    def res_and_w(self, params, batch_t, batch_x, batch_branch_u, batch_branch_ut):
        # Sort temporal coordinates for computing temporal weights
        t_sorted = batch_t.sort()
        # Compute residuals over the full domain
        r_pred = (vmap(vmap(self.r_net, (None, None, 0, None, None)),
                       (None, 0, None, None, None))
                  (params, t_sorted, batch_x, batch_branch_u, batch_branch_ut))

        # Split residuals into chunks
        r_pred = r_pred.reshape(self.num_chunks, -1)
        l = jnp.mean(r_pred**2, axis=1)
        # Compute temporal weights
        w = lax.stop_gradient(jnp.exp(-self.tol * (self.M @ l)))
        return l, w


    @partial(jit, static_argnums=(0,))
    def losses(self, params, batch_branch_u, batch_branch_ut, batch_res_u, batch_t, batch_x):
        if self.config.is_physics:
            batch_t = batch_t.squeeze()
            batch_x = batch_x.squeeze()
        if self.config.is_data_u:
            u_pred = vmap(vmap(vmap(self.u_net, (None, None, 0, None, None)),
                    (None, 0, None, None, None)
                ),(None, None, None, 0, 0) )(params, self.t_all, self.x_all, batch_branch_u, batch_branch_ut)
            data_u_loss = jnp.mean((u_pred- batch_res_u*self.u_max) ** 2)

        if self.config.is_physics:
            # Residual loss
            if self.config.weighting.use_causal == True:
                # raise NotImplementedError("Causal weighting is not implemented yet. Exiting...")
                l, w = self.res_and_w(params, batch_t, batch_x, batch_branch_u, batch_branch_ut)
                res_loss = jnp.mean(l * w)
            else:

                r_pred = (vmap(vmap(vmap(self.r_net, (None, None, 0, None, None)),
                           (None, 0, None, None, None)),
                              (None, None, None, 0, 0))
                          (params, batch_t, batch_x, batch_branch_u, batch_branch_ut))

                res_loss = jnp.mean((r_pred) ** 2)
            if self.config.is_physics_f:
                r_f_pred = (vmap(vmap(self.r_f_net, (None, 0, None, None, None)),
                                (None, None, None, 0, 0))
                            (params, batch_t, self.xB, batch_branch_u, batch_branch_ut))
                res_f_loss = jnp.mean((r_f_pred) ** 2)


        if self.config.is_ic:
            # # Initial condition loss
            u_t0_x_pred = vmap( vmap(self.u_net, in_axes=(None, None, 0, None, None)), in_axes=(None, None, None, 0, 0)
                        )(params, self.t0, self.x_all, batch_branch_u, batch_branch_ut )
            ut_t0_x_pred = vmap( vmap( self.ut_t_x_fn, in_axes=(None, None, 0, None, None)), in_axes=(None, None, None, 0, 0)
                        )(params, self.t0, self.x_all, batch_branch_u, batch_branch_ut )


            ics_loss1 = jnp.mean((u_t0_x_pred-batch_branch_u) ** 2)
            ics_loss2 = jnp.mean((ut_t0_x_pred-batch_branch_ut) ** 2)
        if self.config.is_bc:
            # Boundary condition loss
            u_t_x0_pred = vmap( vmap(self.u_net, in_axes=(None, 0, None, None, None)), in_axes=(None, None, None, 0, 0)
                        )(params, self.t_all, self.x0, batch_branch_u, batch_branch_ut )
            u_t_x1_pred = vmap( vmap(self.u_net, in_axes=(None, 0, None, None, None)), in_axes=(None, None, None, 0, 0)
                        )(params, self.t_all, self.x1, batch_branch_u, batch_branch_ut )
            uxx_t_x0_pred = vmap( vmap(self.uxx_t_x_fn, in_axes=(None, 0, None, None, None)), in_axes=(None, None, None, 0, 0)
                        )(params, self.t_all, self.x0, batch_branch_u, batch_branch_ut )
            uxx_t_x1_pred = vmap( vmap(self.uxx_t_x_fn, in_axes=(None, 0, None, None, None)), in_axes=(None, None, None, 0, 0)
                        )(params, self.t_all, self.x1, batch_branch_u, batch_branch_ut )

            bcs_loss1 = jnp.mean((self.u_t_x0 - u_t_x0_pred) ** 2)
            bcs_loss2 = jnp.mean((self.u_t_x1 - u_t_x1_pred) ** 2)
            bcs_loss3 = jnp.mean((self.uxx_t_x0 - uxx_t_x0_pred) ** 2)
            bcs_loss4 = jnp.mean((self.uxx_t_x1 - uxx_t_x1_pred) ** 2)


        loss_dict = {}
        if self.config.is_physics:
            loss_dict.update({
                "res": res_loss,
            })
            if self.config.is_physics_f:
                loss_dict.update({
                    "res_f": res_f_loss,
                })
        if self.config.is_data_u:
            loss_dict.update({
                "data_u": data_u_loss
            })
        if self.config.is_ic:
            loss_dict.update({
                "ics1": ics_loss1, "ics2": ics_loss2,
            })
        if self.config.is_bc:
            loss_dict.update({
                "bcs1": bcs_loss1, "bcs2": bcs_loss2, "bcs3": bcs_loss3, "bcs4": bcs_loss4
            })

        return loss_dict


    @partial(jit, static_argnums=(0,))
    def compute_l2_error(self, params,  branch_u_pred, branch_ut_pred,u_ref):
        u_pred = self.u_pred_fn(params, self.t_all, self.x_all, branch_u_pred, branch_ut_pred)
        error = jnp.linalg.norm(u_pred - u_ref) / jnp.linalg.norm(u_ref)
        return error

class StringStiffEvaluator(BaseEvaluator):
    def __init__(self, config, model):
        super().__init__(config, model)

    def log_errors(self, params, branch_u_pred, branch_ut_pred, u_ref):
        l2_error = self.model.compute_l2_error(params, branch_u_pred, branch_ut_pred, u_ref)
        self.log_dict["l2_error"] = l2_error

    #TODO: prepare dataset for pred (only the first 0.1T)
    def log_preds(self, params, batch_branch_u, batch_branch_ut, batch_res_u):


        u_pred = (vmap(vmap(self.model.u_net, (None, None, 0, None, None)),
                       (None, 0, None, None, None))
                  (params, self.model.t_all, self.model.x_all, batch_branch_u[0,:], batch_branch_ut[0,:]))

        TT, XX = jnp.meshgrid(self.model.t_all * self.model.time_T, self.model.x_all* self.model.L, indexing="ij")

        fig1, axes = plt.subplots(1, 2, figsize=(12, 4))  # 1 row, 2 columns
        # Left: u_pred
        sc1 = axes[0].scatter(TT, XX, c=u_pred, cmap="jet", s=10)
        axes[0].set_xlabel("Time")
        axes[0].set_ylabel("Space")
        axes[0].set_title("u_pred")
        plt.colorbar(sc1, ax=axes[0], label="u_pred")

        # Right: u_exact
        sc2 = axes[1].scatter(TT, XX, c=batch_res_u[0,:]*self.model.u_max, cmap="jet", s=10)
        # sc2 = axes[1].scatter(TT, XX, c=batch_res_u * self.model.u_max, cmap="jet", s=10)
        axes[1].set_xlabel("Time")
        axes[1].set_ylabel("Space")
        axes[1].set_title("u_exact")
        plt.colorbar(sc2, ax=axes[1], label="u_exact")

        plt.tight_layout()
        self.log_dict["u_pred_vs_u_exact"] = wandb.Image(fig1)
        plt.close(fig1)


    def __call__(self, state, batch_branch_u, batch_branch_ut, u_ref, batch_t, batch_x):
        self.log_dict = super().__call__(state, batch_branch_u, batch_branch_ut, u_ref, batch_t, batch_x)

        if self.config.weighting.use_causal:
            _, causal_weight = self.model.res_and_w(state.params, batch_branch_u, batch_branch_ut, u_ref)
            self.log_dict["cas_weight"] = causal_weight.min()


        if self.config.logging.log_preds:
            self.log_preds(state.params, batch_branch_u, batch_branch_ut, u_ref)


        return self.log_dict
