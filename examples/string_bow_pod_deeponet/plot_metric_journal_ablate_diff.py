import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
# ============================================================
pod_file = "dataset/POD_data_osFac50_train_100samples_new.pkl"

with open("dataset/sample16.pkl", "rb") as f:
    split_indices = pickle.load(f)


fb_list = [20,20,20,20,
           146.66666667,146.66666667,146.66666667,146.66666667,
           273.33333333, 273.33333333, 273.33333333, 273.33333333,
           400, 400, 400, 400]
vb_list = [0.2 , 0.26666667, 0.33333333, 0.4,
           0.2 ,0.26666667, 0.33333333, 0.4,
           0.2 , 0.26666667, 0.33333333, 0.4,
           0.2 , 0.26666667, 0.33333333, 0.4 ]
fb_list = [fb_list[7], fb_list[11]]
vb_list = [vb_list[7], vb_list[11]]
# Path
# ============================================================
save_dir = os.path.abspath(
    os.path.join(
        os.getcwd(),
        "ckpt_server",
        "augtrue",
        "eval_result",
    )
)

# ============================================================
# Loader
# ============================================================

def load_results(file_name):

    file_path = os.path.join(
        save_dir,
        file_name
    )
    with open(file_path, "rb") as f:
        return pickle.load(f)

# ============================================================
# Helper plot function
# ============================================================





def plot_fb_vb_trajectory_1(
    metric,     # (N, 9)
    end1_values=None,  # (9,)
    title="Local response curves over (F_B, v_B)",
    figsize=(10, 10),
    figure_name=''
):


    fig, ax = plt.subplots(figsize=figsize)

    plt.plot(end1_values, metric, marker='o', linewidth=1)

    # ========================================================
    # MAIN AXIS LABELS
    # ========================================================
    ax.set_xlabel(r"$\beta$", fontsize=20)
    ax.set_ylabel(r"$\ell_2$ error", fontsize=20)
    ax.tick_params(axis='both', labelsize=20)
    ax.set_title(title)

    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_dir = os.path.abspath(
        os.path.join(
            os.getcwd(),
            "ckpt_server",
            "augtrue",
            "eval_result",
        )
    )
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, figure_name)
    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    print('')

metric_matrix = []
ind = 7
file_names = {
    "no physics": f"eval_isphFalse_isaugTrue_ispodTrue_ismultiscaleTrue_ds_ind{ind}.pkl",
    "no POD": f"eval_isphTrue_isaugTrue_ispodFalse_ismultiscaleTrue_ds_ind{ind}.pkl",
    "no multi-scale": f"eval_isphTrue_isaugTrue_ispodTrue_ismultiscaleFalse_ds_ind{ind}.pkl",
    "PROMO": f"eval_isphTrue_ds_ind{ind}.pkl",
}

metric_dict = {}

for case, file_name in file_names.items():
    results = load_results(file_name)   # assuming load_results takes a filename
    metric_dict[case] = np.array(results["rel_l21"])


end1_values = np.array(results["end1"])  # 9 points

plt.figure(figsize=(6, 6))

for case, metric in metric_dict.items():
    plt.plot(end1_values, metric, marker='o', linewidth=2, label=case)

plt.xlabel(r"$\beta$", fontsize=20)
plt.ylabel(r"$\ell_2$ error", fontsize=20)
plt.tick_params(axis='both', labelsize=20)
# plt.yscale("log")
# plt.title("Ablation Study", fontsize=20)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=15)
plt.tight_layout()

save_dir = os.path.abspath(
    os.path.join(
        os.getcwd(),
        "ckpt_server",
        "augtrue",
        "eval_result",
    )
)
os.makedirs(save_dir, exist_ok=True)
figure_name = f"L2_1_ablation_diff_ind{ind}.pdf"
save_path = os.path.join(save_dir, figure_name)
plt.savefig(
    save_path,
    dpi=300,
    bbox_inches="tight"
)
plt.show()

print('')

