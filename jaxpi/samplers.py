from abc import ABC, abstractmethod
from functools import partial

import jax.numpy as jnp
from jax import random, pmap, local_device_count, jit, vmap, lax

from torch.utils.data import Dataset


class BaseSampler(Dataset):
    def __init__(self, batch_size, rng_key=random.PRNGKey(1234)):
        self.batch_size = batch_size
        self.key = rng_key
        self.num_devices = local_device_count()

    def __getitem__(self, index):
        "Generate one batch of data"
        self.key, subkey = random.split(self.key)
        keys = random.split(subkey, self.num_devices)
        batch = self.data_generation(keys)
        return batch

    def data_generation(self, key):
        raise NotImplementedError("Subclasses should implement this!")

import jax.numpy as jnp
import jax
def GridSampler(dom, batch_size):

    dom = dom
    dim = dom.shape[0]

    n = int(jnp.sqrt(batch_size))
    assert n * n == batch_size, "batch_size must be a perfect square"
    grid_shape = (n, n)
    "Generates data containing batch_size samples"
    axes = [
        jnp.linspace(dom[d, 0], dom[d, 1], grid_shape[d])
        for d in range(dim)
    ]
    mesh = jnp.meshgrid(*axes, indexing="ij")
    batch = jnp.stack([m.reshape(-1) for m in mesh], axis=-1)

    return batch


class UniformSampler(BaseSampler):
    def __init__(self, dom, batch_size, rng_key=random.PRNGKey(1234)):
        super().__init__(batch_size, rng_key)
        self.dom = dom
        self.dim = dom.shape[0]

    @partial(pmap, static_broadcasted_argnums=(0,))
    def data_generation(self, key):
        "Generates data containing batch_size samples"
        batch = random.uniform(
            key,
            shape=(self.batch_size, self.dim),
            minval=self.dom[:, 0],
            maxval=self.dom[:, 1],
        )


        return batch
class UniformSampler_bow(BaseSampler):
    def __init__(self, dom, batch_size, rng_key=random.PRNGKey(1234), xB=0.5):
        super().__init__(batch_size, rng_key)
        self.dom = dom
        self.dim = dom.shape[0]
        self.xB = xB

    @partial(pmap, static_broadcasted_argnums=(0,))
    def data_generation(self, key):
        batch = random.uniform(
            key,
            shape=(self.batch_size, self.dim),
            minval=self.dom[:, 0],
            maxval=self.dom[:, 1],
        )

        tol = 1e-6
        mask = jnp.abs(batch[:, 1] - self.xB) > tol
        batch = batch[mask]

        return batch


class UniformSampler_Norm(BaseSampler):
    def __init__(self, dom, batch_size, rng_key=random.PRNGKey(1234)):
        super().__init__(batch_size, rng_key)
        self.dom = dom
        self.dim = dom.shape[0]

    @partial(pmap, static_broadcasted_argnums=(0,))
    # for only 1 gpu
    # @partial(jit, static_argnums=(0,))
    def data_generation(self, key):
        "Generates data containing batch_size samples"
        batch = random.uniform(
            key,
            shape=(self.batch_size, self.dim),
            minval=self.dom[:, 0],
            maxval=self.dom[:, 1],
        )

        # # Compute L2 norm per sample (shape: [batch_size, 1])
        # norms = jnp.linalg.norm(batch, axis=0, keepdims=True)
        # norms_broadcast = jnp.broadcast_to(norms, batch.shape)
        # # Avoid division by zero
        # batch = batch / (norms_broadcast + 1e-20)


        return batch



class SpaceSampler(BaseSampler):
    def __init__(self, coords, batch_size, rng_key=random.PRNGKey(1234)):
        super().__init__(batch_size, rng_key)
        self.coords = coords

    @partial(pmap, static_broadcasted_argnums=(0,))
    def data_generation(self, key):
        "Generates data containing batch_size samples"
        idx = random.choice(key, self.coords.shape[0], shape=(self.batch_size,))
        batch = self.coords[idx, :]

        return batch


class TimeSpaceSampler(BaseSampler):
    def __init__(
        self, temporal_dom, spatial_coords, batch_size, rng_key=random.PRNGKey(1234)
    ):
        super().__init__(batch_size, rng_key)

        self.temporal_dom = temporal_dom
        self.spatial_coords = spatial_coords

    @partial(pmap, static_broadcasted_argnums=(0,))
    def data_generation(self, key):
        "Generates data containing batch_size samples"
        key1, key2 = random.split(key)

        temporal_batch = random.uniform(
            key1,
            shape=(self.batch_size, 1),
            minval=self.temporal_dom[0],
            maxval=self.temporal_dom[1],
        )

        spatial_idx = random.choice(
            key2, self.spatial_coords.shape[0], shape=(self.batch_size,)
        )
        spatial_batch = self.spatial_coords[spatial_idx, :]
        batch = jnp.concatenate([temporal_batch, spatial_batch], axis=1)

        return batch



class PreDataSampler:
    def __init__(self,  u, ut, Nt, batch_size, rng_key=random.PRNGKey(1234)):

        self.u = u.T
        self.ut = ut.T
        self.Nt = Nt
        self.Nx_tot = u.shape[0]
        self.Nt_tot = u.shape[1]
        self.batch_size = batch_size
        self.key = rng_key

    def __iter__(self):
        return self

    def __next__(self):

        # split key
        self.key, subkey = random.split(self.key)

        idx = random.choice(subkey, self.Nt_tot -  self.Nt + 1, (self.batch_size,), replace=False)
        branch_u = self.u[idx,:]
        branch_ut = self.ut[idx,:]

        def get_window_ut(i):
            return lax.dynamic_slice(
                self.u,
                (i, 0),  # start indices
                ( self.Nt, self.Nx_tot)  # slice size

            )

        res_u = vmap(get_window_ut)(idx).squeeze() #[20,225,727]

        return branch_u, branch_ut, res_u


class PreDataSampler_percentage:
    def __init__(self,  u, ut, Nt, batch_size, percentage_ind,rng_key=random.PRNGKey(1234)):

        self.u = u.T
        self.ut = ut.T
        self.Nt = Nt
        self.Nx_tot = u.shape[0]
        self.Nt_tot = u.shape[1]
        self.batch_size = batch_size
        self.key = rng_key
        self.p = percentage_ind

    def __iter__(self):
        return self

    def __next__(self):

        # split key
        self.key, subkey = random.split(self.key)

        idx = random.choice(subkey, self.Nt_tot -  self.Nt + 1, (self.batch_size,), replace=False,p=self.p)
        branch_u = self.u[idx,:]
        branch_ut = self.ut[idx,:]

        def get_window_ut(i):
            return lax.dynamic_slice(
                self.u,
                (i, 0),  # start indices
                ( self.Nt, self.Nx_tot)  # slice size

            )
        res_u = vmap(get_window_ut)(idx).squeeze() #[20,225,727]

        return branch_u, branch_ut, res_u


class PreDataSamplerPOD:
    def __init__(self, A_r_u, u, ut, Nt, batch_size, rng_key=random.PRNGKey(1234)):
        self.A_r_u = A_r_u
        self.u = u.T
        self.ut = ut.T
        self.Nt = Nt
        self.N = u.shape[1]
        self.batch_size = batch_size
        self.key = rng_key

    def __iter__(self):
        return self

    def __next__(self):

        # split key
        self.key, subkey = random.split(self.key)

        # sample batch_size indices
        idx = random.choice(
            subkey,
            self.N - self.Nt + 1,
            (self.batch_size,),
            replace=False
        )

        # branch inputs
        branch_u = self.u[idx,:]
        branch_ut = self.ut[idx,:]

        def get_window(i):
            return lax.dynamic_slice(
                self.A_r_u,
                (0, i),  # start indices
                (self.A_r_u.shape[0], self.Nt)  # slice size
            ).T
        # vmap across batch
        res_A_r_u = vmap(get_window)(idx)

        return branch_u, branch_ut, res_A_r_u



class PreDataSamplerPOD_percentage:
    def __init__(self, A_r_u, u, ut, Nt, batch_size,percentage_ind, rng_key=random.PRNGKey(1234)):
        self.A_r_u = A_r_u
        self.u = u.T
        self.ut = ut.T
        self.Nt = Nt
        self.N = u.shape[1]
        self.batch_size = batch_size
        self.key = rng_key
        self.p =percentage_ind


    def __iter__(self):
        return self

    def __next__(self):

        # split key
        self.key, subkey = random.split(self.key)

        # sample batch_size indices
        idx = random.choice(
            subkey,
            a=self.N - self.Nt + 1,
            shape=(self.batch_size,),
            replace=False,
            p=self.p
        )

        # branch inputs
        branch_u = self.u[idx,:]
        branch_ut = self.ut[idx,:]


        def get_window(i):
            return lax.dynamic_slice(
                self.A_r_u,
                (0, i),  # start indices
                (self.A_r_u.shape[0], self.Nt)  # slice size
            ).T
        # vmap across batch
        res_A_r_u = vmap(get_window)(idx)

        return branch_u, branch_ut, res_A_r_u

