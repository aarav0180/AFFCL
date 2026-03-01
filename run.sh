#!/usr/bin/env bash
# -----------------------------------------------------------------------
# run.sh – convenience launcher for AF-FCL experiments
#
# Usage:
#   bash run.sh               # full MNIST-SVHN-FASHION run (GPU 0)
#   bash run.sh test          # quick smoke-test (CPU, 2 clients, 2 tasks)
#   bash run.sh emnist        # EMNIST-Letters baseline run
#   bash run.sh emnist_stable # EMNIST-Letters run with reduced forgetting
#   bash run.sh cifar         # CIFAR-100 run
# -----------------------------------------------------------------------

MODE=${1:-full}
DATADIR=${2:-datasets/PreciseFCL/}
SEED=${3:-2571}

# helper: create split and download data (if needed)
create_split_and_download() {
  local dataset="$1"
  local num_clients="$2"
  local num_tasks="$3"
  echo "[run.sh] Ensuring dataset and split for ${dataset} (clients=${num_clients}, tasks=${num_tasks})"
  python create_data_split.py --dataset "${dataset}" --datadir "${DATADIR}" --num_clients ${num_clients} --num_tasks ${num_tasks} --seed ${SEED}
  if [ $? -ne 0 ]; then
    echo "[run.sh] ERROR: create_data_split.py failed for ${dataset}" >&2
    exit 2
  fi
}

case "$MODE" in

  test)
    # quick smoke test: create split + run
    create_split_and_download "EMNIST-Letters" 2 2
    python main.py \
      --dataset        EMNIST-Letters \
      --datadir        "${DATADIR}" \
      --num_clients    2 \
      --num_tasks      2 \
      --num_glob_iters 4 \
      --local_epochs   2 \
      --flow_epoch     1 \
      --batch_size     32 \
      --device         cpu \
      --seed           ${SEED} \
      --debug \
      --target_dir_name output_test
    ;;

  full)
    create_split_and_download "MNIST-SVHN-FASHION" 10 6
    CUDA_VISIBLE_DEVICES=0 python main.py \
      --dataset        MNIST-SVHN-FASHION \
      --datadir        "${DATADIR}" \
      --num_clients    10 \
      --num_tasks      6 \
      --algorithm      PreciseFCL \
      --num_glob_iters 60 \
      --local_epochs   100 \
      --lr             1e-4 \
      --flow_lr        1e-3 \
      --k_loss_flow    0.1 \
      --k_flow_lastflow 0 \
      --flow_explore_theta 0 \
      --fedprox_k      0.001 \
      --device         cuda \
      --seed           ${SEED} \
      --target_dir_name output
    ;;

  emnist)
    create_split_and_download "EMNIST-Letters" 8 6
    CUDA_VISIBLE_DEVICES=0 python main.py \
      --dataset        EMNIST-Letters \
      --datadir        "${DATADIR}" \
      --num_clients    8 \
      --num_tasks      6 \
      --algorithm      PreciseFCL \
      --num_glob_iters 60 \
      --local_epochs   100 \
      --lr             1e-4 \
      --flow_lr        1e-4 \
      --k_loss_flow    0.5 \
      --k_flow_lastflow 0.4 \
      --flow_explore_theta 0 \
      --device         cuda \
      --seed           ${SEED} \
      --target_dir_name output_emnist
    ;;

  emnist_stable)
    # More conservative hyperparameters aimed at reducing catastrophic forgetting
    create_split_and_download "EMNIST-Letters" 8 6
    CUDA_VISIBLE_DEVICES=0 python main.py \
      --dataset        EMNIST-Letters \
      --datadir        "${DATADIR}" \
      --num_clients    8 \
      --num_tasks      6 \
      --algorithm      PreciseFCL \
      --num_glob_iters 120 \
      --local_epochs   10 \
      --lr             1e-4 \
      --flow_lr        1e-4 \
      --k_loss_flow    0.5 \
      --k_flow_lastflow 0.4 \
      --k_kd_last_cls  0.5 \
      --k_kd_global_cls 0.5 \
      --k_kd_feature   1.0 \
      --flow_explore_theta 0 \
      --device         cuda \
      --seed           ${SEED} \
      --target_dir_name output_emnist_stable
    ;;

  cifar)
    create_split_and_download "CIFAR100" 10 4
    CUDA_VISIBLE_DEVICES=0 python main.py \
      --dataset        CIFAR100 \
      --datadir        "${DATADIR}" \
      --num_clients    10 \
      --num_tasks      4 \
      --algorithm      PreciseFCL \
      --num_glob_iters 40 \
      --local_epochs   400 \
      --lr             1e-3 \
      --flow_lr        5e-3 \
      --k_loss_flow    0.5 \
      --k_flow_lastflow 0.1 \
      --flow_explore_theta 0.1 \
      --fedprox_k      0.001 \
      --device         cuda \
      --seed           ${SEED} \
      --target_dir_name output_cifar
    ;;

  all)
    # Create splits & download for all supported datasets, do not run training
    create_split_and_download "MNIST-SVHN-FASHION" 10 6
    create_split_and_download "EMNIST-Letters" 8 6
    create_split_and_download "CIFAR100" 10 4
    echo "All splits created and datasets downloaded to ${DATADIR}"
    ;;

  *)
    echo "Unknown mode: $MODE"
    echo "Usage: bash run.sh [test|full|emnist|cifar|all] [datadir] [seed]"
    exit 1
    ;;
esac
