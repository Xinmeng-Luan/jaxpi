from functools import partial
from typing import Any, Callable, Sequence, Tuple, Optional, Union, Dict

from flax import linen as nn
from flax.core.frozen_dict import freeze

from jax import random, jit, vmap
import jax.numpy as jnp
from jax.nn.initializers import glorot_normal, normal, zeros, constant
import jax.lax as lax
import jax
jax.config.update("jax_enable_x64", True)

activation_fn = {
    "relu": nn.relu,
    "gelu": nn.gelu,
    "swish": nn.swish,
    "sigmoid": nn.sigmoid,
    "tanh": jnp.tanh,
    "sin": jnp.sin,
}

def _get_activation(str):
    if str in activation_fn:
        return activation_fn[str]

    else:
        raise NotImplementedError(f"Activation {str} not supported yet!")


def _weight_fact(init_fn, mean, stddev):
    def init(key, shape):
        key1, key2 = random.split(key)
        w = init_fn(key1, shape)
        g = mean + normal(stddev)(key2, (shape[-1],))
        g = jnp.exp(g)
        v = w / g
        return g, v

    return init


class PeriodEmbs(nn.Module):
    period: Tuple[float]  # Periods for different axes
    axis: Tuple[int]  # Axes where the period embeddings are to be applied
    trainable: Tuple[
        bool
    ]  # Specifies whether the period for each axis is trainable or not

    def setup(self):
        # Initialize period parameters as trainable or constant and store them in a flax frozen dict
        period_params = {}
        for idx, is_trainable in enumerate(self.trainable):
            if is_trainable:
                period_params[f"period_{idx}"] = self.param(
                    f"period_{idx}", constant(self.period[idx]), ()
                )
            else:
                period_params[f"period_{idx}"] = self.period[idx]

        self.period_params = freeze(period_params)

    @nn.compact
    def __call__(self, x):
        """
        Apply the period embeddings to the specified axes.
        """
        y = []

        for i, xi in enumerate(x):
            if i in self.axis:
                idx = self.axis.index(i)
                period = self.period_params[f"period_{idx}"]
                y.extend([jnp.cos(period * xi), jnp.sin(period * xi)])
            else:
                y.append(xi)

        return jnp.hstack(y)

class AtomSin(nn.Module):
    fourier_N: int

    @nn.compact
    def __call__(self, x, w):
        """
        x: coordinate (batchsize, 1)
        w: atom weight (N_fourier,)
        """

        x = jnp.atleast_1d(x) # (16,1)

        # Fixed frequencies: n * pi
        n = jnp.arange(1, self.fourier_N + 1)  # (N_fourier,) (8,)
        k = n * jnp.pi     # (N_fourier,) (8,)

        # Fourier features
        f = jnp.sin(jnp.outer(x, k))           #  (16,1,8)

        w_norm = jnp.linalg.norm(w)

        y = jnp.tensordot(f, w, axes=([-1], [0]))  # (16,1)
        y = w_norm * y # (16,1)

        return y



class UNetEncoder2D(nn.Module):
    arch_name: Optional[str] = "UNetEncoder2D"
    num_layers: int = 4
    base_dim: int = 32
    out_dim: int = 128
    kernel_size: int = 3
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        """
        x: (batch, H, W) or (batch, H, W, C)
        """

        # Ensure channel dimension
        if x.ndim == 3:
            x = x[..., None]  # (batch size, height, weight, channel size)

        skips = []

        # Encoder (downsampling path)
        for i in range(self.num_layers):
            features = self.base_dim * (2 ** i)

            x = ConvBlock(features, self.kernel_size, self.activation)(x)
            skips.append(x)

            # Downsample
            x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2), padding="SAME")

        #  Bottleneck
        x = ConvBlock(self.base_dim * (2 ** self.num_layers), self.kernel_size, self.activation)(x)

        # Flatten + projection
        x = x.reshape(x.shape[0], -1)
        x = nn.Dense(self.out_dim, kernel_init=nn.initializers.glorot_normal())(x)

        return x






class FourierEmbs(nn.Module):
    embed_scale: float
    embed_dim: int

    @nn.compact
    def __call__(self, x):
        kernel = self.param(
            "kernel", normal(self.embed_scale), (x.shape[-1], self.embed_dim // 2)
        )
        y = jnp.concatenate(
            [jnp.cos(jnp.dot(x, kernel)), jnp.sin(jnp.dot(x, kernel))], axis=-1
        )
        return y


class MultiFourierEmbs(nn.Module):
    multi_embed_scale: tuple   # e.g. (1.0, 2.0, 4.0, 8.0)
    embed_dim: int        # total dim PER SCALE (must be even)

    @nn.compact
    def __call__(self, x):
        outs = []

        for i, scale in enumerate(self.multi_embed_scale):
            kernel = self.param(
                f"kernel_{i}",
                normal(scale),
                (x.shape[-1], self.embed_dim // 2),
            )

            proj = jnp.dot(x, kernel)
            emb = jnp.concatenate(
                [jnp.cos(proj), jnp.sin(proj)], axis=-1
            )
            outs.append(emb)

        return jnp.concatenate(outs, axis=-1)


class Dense(nn.Module):
    features: int
    kernel_init: Callable = glorot_normal()
    bias_init: Callable = zeros
    reparam: Union[None, Dict] = None

    @nn.compact
    def __call__(self, x):
        if self.reparam is None:
            kernel = self.param(
                "kernel", self.kernel_init, (x.shape[-1], self.features)
            )

        elif self.reparam["type"] == "weight_fact":
            g, v = self.param(
                "kernel",
                _weight_fact(
                    self.kernel_init,
                    mean=self.reparam["mean"],
                    stddev=self.reparam["stddev"],
                ),
                (x.shape[-1], self.features),
            )
            kernel = g * v

        bias = self.param("bias", self.bias_init, (self.features,))

        y = jnp.dot(x, kernel) + bias

        return y

class ConvBlock1d(nn.Module):
    features: int
    kernel_size: int
    activation: str

    @nn.compact
    def __call__(self, x, train: bool = True):
        act = _get_activation(self.activation)

        x = nn.Conv(
            features=self.features,
            kernel_size=(self.kernel_size,),
            padding="SAME",
            dtype=jnp.float64,
            param_dtype=jnp.float64,
        )(x)
        x = act(x)

        x = nn.Conv(
            features=self.features,
            kernel_size=(self.kernel_size,),
            padding="SAME",
            dtype=jnp.float64,
            param_dtype=jnp.float64,
        )(x)
        x = act(x)

        x = nn.LayerNorm(
            dtype=jnp.float64,
            param_dtype=jnp.float64,
        )(x)

        return x
class CNN_Encoder(nn.Module):
    hidden_dim: int
    activation: str = "gelu"

    @nn.compact
    def __call__(self, u, is_train: bool = True):

        u = u.astype(jnp.float64)

        if u.ndim == 1:
            u = u[..., None]  # (83, 1)

        x = ConvBlock1d(16, 3, self.activation)(u, train=is_train)
        x = nn.max_pool(x, (3,), (3,), padding="SAME")

        x = ConvBlock1d(32, 3, self.activation)(x, train=is_train)
        x = nn.max_pool(x, (3,), (3,), padding="SAME")

        x = ConvBlock1d(32, 3, self.activation)(x, train=is_train)
        x = nn.max_pool(x, (3,), (3,), padding="SAME")

        x = nn.max_pool(x, (4,), (4,), padding="VALID")

        x = nn.Conv(
            self.hidden_dim,
            (1,),
            dtype=jnp.float64,
            param_dtype=jnp.float64,
        )(x)

        x = _get_activation(self.activation)(x)
        x = nn.LayerNorm(dtype=jnp.float64, param_dtype=jnp.float64)(x)

        return jnp.squeeze(x).astype(jnp.float64)
class Mlp(nn.Module):
    arch_name: Optional[str] = "Mlp"
    num_layers: int = 4
    hidden_dim: int = 256
    out_dim: int = 1
    activation: str = "tanh"
    periodicity: Union[None, Dict] = None
    fourier_emb: Union[None, Dict] = None
    reparam: Union[None, Dict] = None

    def setup(self):
        self.activation_fn = _get_activation(self.activation)

    @nn.compact
    def __call__(self, x):
        if self.periodicity:
            x = PeriodEmbs(**self.periodicity)(x)

        if self.fourier_emb:
            x = FourierEmbs(**self.fourier_emb)(x)

        for _ in range(self.num_layers):
            x = Dense(features=self.hidden_dim, reparam=self.reparam)(x)
            x = self.activation_fn(x)

        x = Dense(features=self.out_dim, reparam=self.reparam)(x)
        return x


class Mlp_1layer(nn.Module):
    arch_name: Optional[str] = "Mlp_1layer"
    num_layers: int = 4
    hidden_dim: int = 256
    out_dim: int = 1
    activation: str = "tanh"
    periodicity: Union[None, Dict] = None
    fourier_emb: Union[None, Dict] = None
    reparam: Union[None, Dict] = None

    def setup(self):
        self.activation_fn = _get_activation(self.activation)

    @nn.compact
    def __call__(self, x):
        if self.periodicity:
            x = PeriodEmbs(**self.periodicity)(x)

        if self.fourier_emb:
            x = FourierEmbs(**self.fourier_emb)(x)

        for _ in range(self.num_layers):
            x = Dense(features=self.hidden_dim, reparam=self.reparam)(x)
            x = self.activation_fn(x)

        x = Dense(features=self.out_dim, reparam=self.reparam)(x)
        x = self.activation_fn(x)
        return x

class ModifiedMlp(nn.Module):
    arch_name: Optional[str] = "ModifiedMlp"
    num_layers: int = 4
    hidden_dim: int = 256
    out_dim: int = 1
    activation: str = "tanh"
    periodicity: Union[None, Dict] = None
    fourier_emb: Union[None, Dict] = None
    multi_fourier_emb: Union[None, Dict] = None
    reparam: Union[None, Dict] = None

    def setup(self):
        self.activation_fn = _get_activation(self.activation)

    @nn.compact
    def __call__(self, x):
        if self.periodicity:
            x = PeriodEmbs(**self.periodicity)(x)

        if self.fourier_emb:
            x = FourierEmbs(**self.fourier_emb)(x)

        if self.multi_fourier_emb:
            x = MultiFourierEmbs(**self.multi_fourier_emb)(x)

        u = Dense(features=self.hidden_dim, reparam=self.reparam)(x)
        v = Dense(features=self.hidden_dim, reparam=self.reparam)(x)

        u = self.activation_fn(u)
        v = self.activation_fn(v)

        for _ in range(self.num_layers):
            x = Dense(features=self.hidden_dim, reparam=self.reparam)(x)
            x = self.activation_fn(x)
            x = x * u + (1 - x) * v

        x = Dense(features=self.out_dim, reparam=self.reparam)(x)
        return x


class MlpBlock(nn.Module):
    num_layers: int
    hidden_dim: int
    out_dim: int
    activation: str
    reparam: Union[None, Dict]
    final_activation: bool

    def setup(self):
        self.activation_fn = _get_activation(self.activation)

    @nn.compact
    def __call__(self, x):
        for _ in range(self.num_layers):
            x = Dense(features=self.hidden_dim, reparam=self.reparam)(x)
            x = self.activation_fn(x)

        x = Dense(features=self.out_dim, reparam=self.reparam)(x)
        if self.final_activation:
            x = self.activation_fn(x)

        return x


class DeepONet(nn.Module):
    arch_name: Optional[str] = "DeepONet"
    num_branch_layers: int = 4
    num_trunk_layers: int = 4
    hidden_dim: int = 256
    out_dim: int = 1
    activation: str = "tanh"
    periodicity: Union[None, Dict] = None
    fourier_emb1: Union[None, Dict] = None
    fourier_emb2: Union[None, Dict] = None
    reparam: Union[None, Dict] = None

    def setup(self):
        self.activation_fn = _get_activation(self.activation)

    @nn.compact
    def __call__(self, u, x):

        u = Mlp(
            num_layers=self.num_branch_layers,
            hidden_dim=self.hidden_dim,
            out_dim=self.hidden_dim,
            activation=self.activation,
            periodicity=self.periodicity,
            fourier_emb=self.fourier_emb2,
            reparam=self.reparam,
        )(u)


        x = Mlp(
            num_layers=self.num_trunk_layers,
            hidden_dim=self.hidden_dim,
            out_dim=self.hidden_dim,
            activation=self.activation,
            periodicity=self.periodicity,
            fourier_emb=self.fourier_emb1,
            reparam=self.reparam,
        )(x)

        y = u * x
        y = self.activation_fn(y)
        y = Dense(features=self.out_dim, reparam=self.reparam)(y)
        return y

class DeepONet_Bow(nn.Module):
    arch_name: Optional[str] = "DeepONet_Bow"
    num_branch_layers: int = 4
    num_trunk_layers: int = 4
    hidden_dim: int = 256
    out_dim: int = 1
    activation: str = "tanh"
    periodicity: Union[None, Dict] = None
    fourier_emb_t: Union[None, Dict] = None
    fourier_emb_x: Union[None, Dict] = None
    fourier_emb_u: Union[None, Dict] = None
    fourier_emb_ut: Union[None, Dict] = None
    reparam: Union[None, Dict] = None

    def setup(self):
        self.activation_fn = _get_activation(self.activation)


    @nn.compact
    def __call__(self, t,x, u, ut):

        u = ModifiedMlp(
            num_layers=self.num_branch_layers,
            hidden_dim=self.hidden_dim,
            out_dim=self.hidden_dim,
            activation=self.activation,
            periodicity=self.periodicity,
            fourier_emb=self.fourier_emb_u,
            reparam=self.reparam,
        )(u)

        ut = ModifiedMlp(
            num_layers=self.num_branch_layers,
            hidden_dim=self.hidden_dim,
            out_dim=self.hidden_dim,
            activation=self.activation,
            periodicity=self.periodicity,
            fourier_emb=self.fourier_emb_ut,
            reparam=self.reparam,
        )(ut)


        t = ModifiedMlp(
            num_layers=self.num_trunk_layers,
            hidden_dim=self.hidden_dim,
            out_dim=self.hidden_dim,
            activation=self.activation,
            periodicity=self.periodicity,
            fourier_emb=self.fourier_emb_t,
            reparam=self.reparam,
        )(t)

        x = ModifiedMlp(
            num_layers=self.num_trunk_layers,
            hidden_dim=self.hidden_dim,
            out_dim=self.hidden_dim,
            activation=self.activation,
            periodicity=self.periodicity,
            fourier_emb=self.fourier_emb_x,
            reparam=self.reparam,
        )(x)

        y = u * ut * t * x
        y = self.activation_fn(y)
        y = Dense(features=self.out_dim, reparam=self.reparam)(y)
        return y.squeeze()


class DeepONet_POD_Bow(nn.Module):
    arch_name: Optional[str] = "DeepONet_POD_Bow"
    num_branch_layers: int = 4
    num_trunk_layers: int = 4
    hidden_dim: int = 256
    out_dim: int = 1
    activation: str = "tanh"
    periodicity: Union[None, Dict] = None
    fourier_emb_t: Union[None, Dict] = None
    fourier_emb_u: Union[None, Dict] = None
    fourier_emb_ut: Union[None, Dict] = None
    reparam: Union[None, Dict] = None
    r: int = 4
    is_multi_dense: bool = True
    is_train: bool = True
    is_enc_cnn: bool = True

    def setup(self):
        self.activation_fn = _get_activation(self.activation)
        t_Net = []

        for i in range(self.r):
            t_Net.append(
                ModifiedMlp(
                    num_layers=self.num_trunk_layers,
                    hidden_dim=self.hidden_dim,
                    out_dim=self.hidden_dim,
                    activation=self.activation,
                    periodicity=self.periodicity,
                    fourier_emb=self.fourier_emb_t[i],
                    reparam=self.reparam,
                )
            )
        self.t_Net = t_Net

    @nn.compact
    def __call__(self, t, u, ut):

        t_out = [net(t) for net in self.t_Net]

        u = ModifiedMlp(
            num_layers=self.num_branch_layers,
            hidden_dim=self.hidden_dim,
            out_dim=self.hidden_dim,
            activation=self.activation,
            periodicity=self.periodicity,
            fourier_emb=self.fourier_emb_u,
            reparam=self.reparam,
        )(u)

        ut = ModifiedMlp(
            num_layers=self.num_branch_layers,
            hidden_dim=self.hidden_dim,
            out_dim=self.hidden_dim,
            activation=self.activation,
            periodicity=self.periodicity,
            fourier_emb=self.fourier_emb_ut,
            reparam=self.reparam,
        )(ut)

        # dense_layer = Dense(features=self.out_dim, reparam=self.reparam)
        A_r = jnp.stack([t_outi * u * ut for t_outi in t_out], axis=0)
        A_r = self.activation_fn(A_r)

        if self.is_multi_dense:
            dense_layers = [
                Dense(features=self.out_dim, reparam=self.reparam, name=f"dense_{i}")
                for i in range(self.r)
            ]
            A_r = jnp.stack(
                [layer(A_r[i]) for i, layer in enumerate(dense_layers)],
                axis=0,
            )
        else:
            dense_layer = Dense(features=self.out_dim, reparam=self.reparam)
            A_r = vmap(dense_layer)(A_r)

        A_r = A_r.squeeze()


        return A_r



class DeepONet_POD_Bow_multi_trunk(nn.Module):
    arch_name: Optional[str] = "DeepONet_POD_Bow_multi_trunk"
    num_branch_layers: int = 4
    num_trunk_layers: int = 4
    hidden_dim: int = 256
    out_dim: int = 1
    activation: str = "tanh"
    periodicity: Union[None, Dict] = None
    fourier_emb_t: Union[None, Dict] = None
    fourier_emb_u: Union[None, Dict] = None
    fourier_emb_ut: Union[None, Dict] = None
    reparam: Union[None, Dict] = None
    r: int = 4
    is_multi_dense: bool = True
    is_train: bool = False
    is_enc_cnn: bool = False

    def setup(self):
        self.activation_fn = _get_activation(self.activation)
        if self.is_enc_cnn:
            self.u_encoder = CNN_Encoder(hidden_dim=self.hidden_dim)
            self.ut_encoder = CNN_Encoder(hidden_dim=self.hidden_dim)

        t_Net = []

        for i in range(self.r):
            t_Net.append(
                ModifiedMlp(
                    num_layers=self.num_trunk_layers,
                    hidden_dim=self.hidden_dim,
                    out_dim=self.hidden_dim,
                    activation=self.activation,
                    periodicity=self.periodicity,
                    fourier_emb=self.fourier_emb_t[i],
                    reparam=self.reparam,
                )
            )
        self.t_Net = t_Net

        u_Net = []
        for i in range(self.r):
            u_Net.append(
                ModifiedMlp(
                    num_layers=self.num_branch_layers,
                    hidden_dim=self.hidden_dim,
                    out_dim=self.hidden_dim,
                    activation=self.activation,
                    periodicity=self.periodicity,
                    fourier_emb=None,
                    reparam=self.reparam,
                )
            )
        self.u_Net = u_Net

        ut_Net = []
        for i in range(self.r):
            ut_Net.append(
                ModifiedMlp(
                    num_layers=self.num_branch_layers,
                    hidden_dim=self.hidden_dim,
                    out_dim=self.hidden_dim,
                    activation=self.activation,
                    periodicity=self.periodicity,
                    fourier_emb=None,
                    reparam=self.reparam,
                )
            )
        self.ut_Net = ut_Net

    @nn.compact
    def __call__(self, t, u, ut):
        # u(83,)
        if self.is_enc_cnn:
            u = self.u_encoder(u, self.is_train)
            ut = self.ut_encoder(ut, self.is_train)

        t_out = [net(t) for net in self.t_Net]
        u_out = [net(u) for net in self.u_Net]
        ut_out = [net(ut) for net in self.ut_Net]

        A_r = jnp.stack([ t_outi * u_outi * ut_outi for t_outi, u_outi, ut_outi in zip(t_out, u_out, ut_out)], axis=0)
        A_r = self.activation_fn(A_r)

        # map Dense over first axis (modes)
        if self.is_multi_dense:
            dense_layers = [
                Dense(features=self.out_dim, reparam=self.reparam, name=f"dense_{i}")
                for i in range(self.r)
            ]
            A_r = jnp.stack(
                [layer(A_r[i]) for i, layer in enumerate(dense_layers)],
                axis=0,
            )
        else:
            dense_layer = Dense(features=self.out_dim, reparam=self.reparam)
            A_r = vmap(dense_layer)(A_r)  # shape: (r, batch, out_dim)

        A_r = A_r.squeeze() #



        return A_r


