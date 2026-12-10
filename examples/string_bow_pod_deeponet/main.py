#DETERMINISTIC=1;XLA_FLAGS=--xla_gpu_autotune_level=0;CUDA_HOME=/usr/local/cuda-12.9;LD_LIBRARY_PATH=/home/xinmeng/miniconda3/pkgs/cudnn-9.8.0.87-cuda12.8/lib:$LD_LIBRARY_PATH

import os
# Set CUDA 12.8 paths
cuda_home = "/usr/local/cuda-12.8"

os.environ["PATH"] = f"{cuda_home}/bin:" + os.environ.get("PATH", "")
os.environ["LD_LIBRARY_PATH"] = f"{cuda_home}/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")

print("PATH =", os.environ["PATH"])
print("LD_LIBRARY_PATH =", os.environ["LD_LIBRARY_PATH"])


# os.environ["DISPLAY"] = "localhost:10.0"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
# os.environ["XLA_FLAGS"] = (
#     "--xla_cpu_multi_thread_eigen=false "
#     "intra_op_parallelism_threads=1"
# )

# Ensure LD_LIBRARY_PATH points to conda cudnn (optional for PyCharm)
conda_lib = os.environ.get("CONDA_PREFIX", "") + "/lib"
os.environ["LD_LIBRARY_PATH"] = f"{conda_lib}:{os.environ.get('LD_LIBRARY_PATH','')}"
# os.environ["WANDB_START_METHOD"] = "thread"



from absl import app
from absl import flags

from ml_collections import config_flags

import jax
jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", True)
# jax.config.update("jax_platform_name", "gpu")

assert len(jax.devices()) == 1

import train as train #train
import eval_journal_fig_single_1point as eval
# import train_fb_vb as train #train
# import eval_fb_vb as eval

FLAGS = flags.FLAGS

flags.DEFINE_string("workdir", ".", "Directory to store model data.")

config_flags.DEFINE_config_file(
    "config",
    "./configs/ablation_fbvb.py",
    "File path to the training hyperparameter configuration.",
    lock_config=True,

)



def main(argv):
    if FLAGS.config.mode == "train":
        train.train_and_evaluate(FLAGS.config, FLAGS.workdir)

    elif FLAGS.config.mode == "eval":
        eval.evaluate(FLAGS.config, FLAGS.workdir)


if __name__ == "__main__":
    flags.mark_flags_as_required(["config", "workdir"])
    app.run(main)
