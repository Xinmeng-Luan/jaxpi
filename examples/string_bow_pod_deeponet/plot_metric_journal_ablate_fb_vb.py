import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from matplotlib.ticker import FixedLocator, FormatStrFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
# ============================================================


pod_file = "dataset/POD_data_osFac50_train_100samples_woodhouse_new.pkl"

with open("dataset/sample16.pkl", "rb") as f:
    split_indices = pickle.load(f)


fb_list = [20,20,20,20,
           146.66666667,146.66666667,146.66666667,146.66666667,
           273.33333333, 273.33333333, 273.33333333, 273.33333333,
           400, 400, 400, 400]
vb_list = [0.1 , 0.16666667, 0.23333333, 0.3,
           0.1 ,0.16666667, 0.23333333, 0.3,
           0.1 , 0.16666667, 0.23333333, 0.3,
           0.1 , 0.16666667, 0.23333333, 0.3 ]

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
def load_results(i):
    file_path = os.path.join(
        save_dir,
        f"eval_isphTrue_isaugTrue_ispodTrue_ismultiscaleFalse_ds_ind{i}_woodhouse.pkl"
    )
    with open(file_path, "rb") as f:
        return pickle.load(f)

# ============================================================
# Helper plot function
# ============================================================


import numpy as np
import matplotlib.pyplot as plt

def plot_fb_vb_trajectory_9(
    fb_list,
    vb_list,
    metric_matrix,     # (N, 9)
    end1_values=None,  # (9,)
    title="Local response curves over (F_B, v_B)",
    figsize=(10, 10),
    inset_scale=0.25,   # size of mini axis
    sub_title = "NCC",
    sub_x_label=r"$\beta$",
    figure_name=''
):

    fb_list = np.array(fb_list)
    vb_list = np.array(vb_list)
    metric_matrix = np.array(metric_matrix)

    fig, ax = plt.subplots(figsize=figsize)

    N = len(fb_list)

    # ========================================================
    # default x-axis if not provided
    # ========================================================
    if end1_values is None:
        end1_values = np.arange(metric_matrix.shape[1])

    for i in range(N):

        fb = fb_list[i]
        vb = vb_list[i]
        metrics = metric_matrix[i]

        # ====================================================
        # MAIN POINT (F_B, V_B)
        # ====================================================
        ax.scatter(
            fb,
            vb,
            facecolors='none',
            edgecolors='black',
            s=180,
            linewidths=2,
            zorder=10
        )
        ax.set_xlim(0, 500)
        ax.set_ylim(0.075, 0.38)

        # ====================================================
        # INSET AXIS (mini curve near each point)
        # ====================================================

        axins = inset_axes(
            ax,
            width=inset_scale,
            height=inset_scale,
            loc="lower left",
            bbox_to_anchor=(fb, vb),
            bbox_transform=ax.transData,
            borderpad=0
        )
        axins.tick_params(
            axis='both',
            colors='gray',  # tick + tick labels
            labelsize=15,
            length=2
        )
        if sub_title == r'$\ell_2$ error':
            if i in [0,1,2,3]:
                axins.set_ylim(0, metric_matrix.max())
            else:
                axins.set_ylim(0, 0.9)
        else:
            axins.set_ylim(0, metric_matrix.max())
        axins.set_xlabel(sub_x_label, fontsize=10, color='gray')
        axins.plot(end1_values, metrics, marker='o', linewidth=1)

        axins.xaxis.label.set_color('gray')
        axins.yaxis.label.set_color('gray')
        axins.title.set_color('gray')

        # optional: gray spines (frame)
        for spine in axins.spines.values():
            spine.set_color('gray')
        if i ==3:
            axins.set_title(sub_title, fontsize=15, color='gray')
    # ========================================================
    # MAIN AXIS LABELS
    # ========================================================
    # Four discrete tick positions
    fb_ticks = [20.00, 146.67, 273.33, 400.00]
    vb_ticks = [0.10, 0.17, 0.23, 0.30]

    # Shift tick positions
    ax.xaxis.set_major_locator(FixedLocator(np.array(fb_ticks) + 50))
    ax.yaxis.set_major_locator(FixedLocator(np.array(vb_ticks) + 0.025))

    # Keep original tick labels
    ax.set_xticklabels([f"{x:.2f}" for x in fb_ticks])
    ax.set_yticklabels([f"{y:.2f}" for y in vb_ticks])

    ax.set_xlabel(r"$F_B$ [m$^2$ s$^{-2}$]", fontsize=30)
    ax.set_ylabel(r"$v_B$ [m s$^{-1}$]", fontsize=30)
    ax.tick_params(axis='both', labelsize=25)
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
for i in range(16):
    results = load_results(i)
    metric_matrix.append(np.array(results["rel_l21"]))
metric_matrix = np.array(metric_matrix)
end1_values = np.array(results["end1"])  # 9 points
plot_fb_vb_trajectory_9(
    fb_list=fb_list,
    vb_list=vb_list,
    metric_matrix=metric_matrix,
    end1_values=end1_values,
    title="",
    inset_scale=1.4,
    sub_title = r'$\ell_2$ error',
    sub_x_label=r"$\beta$",
    figure_name = 'L2_1_ablation_fbvb_woodhouse.png'
)


metric_matrix = []
for i in range(16):
    results = load_results(i)
    metric_matrix.append(np.array(results["rel_l22"]))
metric_matrix = np.array(metric_matrix)
end1_values = np.array(results["end2"])  # 9 points
plot_fb_vb_trajectory_9(
    fb_list=fb_list,
    vb_list=vb_list,
    metric_matrix=metric_matrix,
    end1_values=end1_values,
    title="",
    inset_scale=1.4,
    sub_title = r'$\ell_2$ error',
   sub_x_label=r"$\beta$",
   figure_name = 'L2_2_ablation_fbvb_woodhouse.png'
)


print('')