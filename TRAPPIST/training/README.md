# Model training and evaluation

The docker container at `docker://dologarcia/gatr:v9` has the dependencies required to train and test the model. The script `slurm-job.sh` shows how to get the environment and launch a training on BSC cluster and can be easily adapted to other machines.

Optimizer and learning rate: `--optimizer` chooses `adam` (default), `adamW` or `radam` (all from `torch.optim`), `--start-lr` sets the learning rate, and `--optimizer-option key value` passes extra constructor arguments (e.g. `--optimizer-option weight_decay 1e-4`). The learning rate is reduced with `ReduceLROnPlateau` (patience 3) on `train_loss_epoch`; see `configure_optimizers` in `src/models/GATr/Gatr_gamma_pi0.py`.

To run fast detector optimization campaigns, you may want to simplify the model: this can be done for instance by lowering the number of transformer blocks in `src/models/GATr/Gatr_gamma_pi0.py` (and, for the ONNX conversion, in `src/models/GATr/Gatr_onnx.py`).

For evaluation, the same environment can be used. However, TRAPPIST is part of key4hep, so it is recommended to convert the checkpoint to onnx with the script provided in `onnx-conv/` and use the relevant Gaudi algorithms to run evaluation directly with EDM4hep inputs.
If needed, the script `slurm-job-eval.sh` shows how to produce the `.pt` file with the scores.
