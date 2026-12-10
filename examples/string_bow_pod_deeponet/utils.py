
import jax.numpy as jnp
from jax import vmap
import numpy as np
from scipy.io import loadmat
import pickle
import os


# build and save dataset with random initial condition (u,ut)
def get_train_dataset( T_factor,r,ds_ind,friction):
    if friction =='woodhouse':
        pod_file = "dataset/POD_data_osFac50_train_100samples_woodhouse_new.pkl"
    else:
        pod_file = "dataset/POD_data_osFac50_train_100samples_new.pkl"
    with open("dataset/sample16.pkl", "rb") as f:
        split_indices = pickle.load(f)

    # train_idx = split_indices["train_idx"]
    idx = split_indices[ds_ind].squeeze()
    data_dir = 'dataset/data_mat_osFac50'
    if friction == 'woodhouse':
        filename = os.path.join(data_dir, f'u_ut_tot_fb_jj{idx[0]}_vb_ii{idx[1]}_woodhouse.mat')
        # filename = '../../../yamaha_string_pinn/examples/string_bow_pod_deeponet/dataset/data_mat_osFac50/u_ut_tot_fb_jj10_vb_ii7.mat'
    else:
        filename = os.path.join(data_dir, f'u_ut_tot_fb_jj{idx[0]}_vb_ii{idx[1]}.mat')


    # Load .mat file
    data = loadmat(filename)

    # Convert to GPU tensors
    u  = data['U'] #727,22501 727,4501
    ut = data['Ut']
    utt = data['Utt']
    utxx = data['Utxx']
    uxx = data['Uxx']
    uxxxx = data['Uxxxx']
    fb = data['Fb'].squeeze()
    fb = fb[::50]
    vb = data['Vb'].squeeze()
    vb = vb[::50]


    freq = 195.9980 #data["freq"][0][0]
    SR = 44100 # data["SR"][0][0]


    # with open(train_file, "rb") as f:
    #     train_data = pickle.load(f)
    # u = np.array(train_data["U_list"])
    # ut = np.array(train_data["Ut_list"])
    # fb = np.array(train_data["Fb_list"]).squeeze()
    # vb = np.array(train_data["Vb_list"]).squeeze()
    fb_max = np.max(fb)
    vb_max = np.max(vb)
    fb = fb/fb_max
    vb = vb/vb_max

    rho = 4.9167e+03 #data["rho"][0][0]# material density [kg/m^3]
    rad = 4.25e-04 #data["radius"][0][0]#4.25e-04 * 2  # diamter [m]
    A = jnp.pi * (rad)**2 # cross sectional area
    L = 0.32#data["L"][0][0]#0.32 # length [m] 0.649
    T = 43.9#data["T0"][0][0]#43.9# tension [N]
    # E = 4.79e9# Young’s modulus [Pa]
    E = 4.79e9#data["E"][0][0]#0
    I = 1/4 * jnp.pi * (rad)**4
    a = 20 #data["a"][0][0]#100
    kappa = jnp.sqrt(E*I/rho * A)
    c = jnp.sqrt(T/(rho * A))


    ome1 = 2 * jnp.pi * (freq)
    ome2 = 2 * jnp.pi * (freq * 3)
    T60_1 = 5
    T60_2 = 3

    epsl1 = (-c * c + jnp.sqrt(c ** 4 + 4 * kappa **2 * ome1 * ome1)) / (2 * kappa **2)
    epsl2 = (-c * c + jnp.sqrt(c ** 4 + 4 * kappa **2 * ome2 * ome2)) / (2 * kappa **2)

    sigma0 = 6 * jnp.log10(10) / (epsl2 - epsl1) * (epsl2 / T60_1 - epsl1 / T60_2)
    sigma1 = 6 * jnp.log10(10) / (epsl2 - epsl1) * (-1 / T60_1 + 1 / T60_2)

    # FB = 10
    # vB = 0.2
    k1 = jnp.pi / L  # fundamental mode spatial freq
    omega = k1 * c  # fundamental temporal angular freq
    xB = 0.733 #data["excitPos"][0][0]/L #0.733 #* L

    Nt = int(1 / freq * T_factor * SR )
    timeVec = jnp.arange(Nt) / SR
    x_full = jnp.arange(u.shape[0]) / (u.shape[0] - 1) * L
    xB_idx = int(xB  * (x_full.shape[0] - 1))
    Tmax = timeVec.max()

    with open(pod_file, "rb") as f:
        pod_data = pickle.load(f)
    umean = pod_data["U_mean"]
    # r = pod_data["r"]
    A_r = pod_data["A_r"][:r,:]
    A_r= A_r.reshape(r,  100, 22501)
    Ar_ind = (idx[0] - 1) * 10 + (idx[1] - 1)
    A_r = A_r[:, Ar_ind , :]
    Ar_max = jnp.max(A_r, axis=1)
    A_r= A_r / Ar_max[:, None]

    phi = pod_data["Phi_r"][:,:r] #[727,18]
    phi_x = jnp.gradient(phi, x_full, axis=0)
    phi_xx = jnp.gradient(phi_x, x_full, axis=0)
    phi_xxx = jnp.gradient(phi_xx, x_full, axis=0)
    phi_xxxx = jnp.gradient(phi_xxx, x_full, axis=0)


    t_all = jnp.linspace(0, 1, Nt)
    x_all = x_full/ x_full.max()

    u_t_x0 = 0#jnp.zeros(Nt)
    u_t_x1 = 0#jnp.zeros(Nt)
    uxx_t_x0 = 0#jnp.zeros(Nt)
    uxx_t_x1 = 0#jnp.zeros(Nt)

    # t* real value
    return ( u_t_x0, u_t_x1, uxx_t_x0, uxx_t_x1,
             kappa, c, xB, xB_idx, omega, L, t_all, x_all, Nt ,
             Tmax, phi, A_r, umean, Ar_max, phi_xx, u, ut, fb, vb,
             fb_max, vb_max, a, sigma0, sigma1, phi_xxxx,
             utt,utxx,uxx,uxxxx)