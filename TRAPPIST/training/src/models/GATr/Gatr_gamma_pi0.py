
from gatr import GATr, SelfAttentionConfig, MLPConfig
from gatr.interface import embed_point, embed_scalar
import torch
import torch.nn as nn
import numpy as np
import dgl
from src.models.mlp_readout_layer import MLPReadout
from src.utils.train_utils import build_optimizer

import lightning as L
from torch.optim.lr_scheduler import ReduceLROnPlateau
from xformers.ops.fmha import BlockDiagonalMask
import wandb

import torch.nn.functional as F
import pandas as pd


import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score


class GATrGammaPi0Classifier(L.LightningModule):
    """GATr model for binary photon / pi0 identification.

    Each event is the set of calorimeter hits (position x, y, z and energy) of one cluster,
    stored as a DGL graph; a batch is a batched DGL graph. The hits go through GATr, the hit
    embeddings are summed per event and an MLP returns two logits per event: [photon, pi0].

    Fixed hyperparameters (set in __init__):
    blocks : int
        Number of transformer blocks
    hidden_mv_channels : int
        Number of hidden multivector channels
    hidden_s_channels : int
        Number of hidden scalar channels
    """

    def __init__(
        self,
        args,
        dev,
    ):
        super().__init__()
        self.strict_loading = False
        blocks = 8 # original implementation uses 8 blocks
        hidden_mv_channels = 16
        hidden_s_channels = 16
        self.input_dim = 3
        self.output_dim = 2
        self.loss_final = 0
        self.number_b = 0
        self.args = args
        # batch normalization of the hit positions; the attribute name is kept because it is a
        # key of the saved checkpoints (renaming it would silently skip these weights on loading)
        self.ScaledGooeyBatchNorm2_1 = nn.BatchNorm1d(self.input_dim, momentum = 0.1)
        self.gatr = GATr(
            in_mv_channels = 1,
            out_mv_channels = 1,
            #multivector channels: 16-components geometric algebra objects, to capture spatial infos
            hidden_mv_channels = hidden_mv_channels,
            # scalar channels: no geometric structure, should be used to capture non geometric properties
            in_s_channels = None,
            out_s_channels = None,
            hidden_s_channels = hidden_s_channels,
            num_blocks = blocks,
            attention = SelfAttentionConfig(),  # Use default parameters for attention
            mlp = MLPConfig(),  # Use default parameters for MLP
        )
        # To handle class imbalance weights (number of events per each class) can be set when launching then training script
        n_pi0_events = getattr(self.args, "pi0_events", None)
        n_gamma_events = getattr(self.args, "gamma_events", None)
        print(n_pi0_events, n_gamma_events)
        if n_pi0_events is not None and n_gamma_events is not None:
            pos_weight = torch.tensor([n_pi0_events/n_gamma_events, n_gamma_events/n_pi0_events], dtype=torch.float32)
            self.loss_crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(dev))

        self.readout = "sum"   # sum pooling: add features over all points
        self.MLP_layer = MLPReadout(16, 2)   # gives the final output decision


    def forward(self, g, step_count, mask, batch_numbers, eval="", return_train=False):
        """Forward pass.

        Parameters
        ----------
        g : dgl.DGLGraph
            Batched graph, one graph per event; g.ndata["h"] holds [energy, x, y, z] per hit
        step_count, batch_numbers, eval, return_train :
            Not used by the computation
        mask : xformers.ops.fmha.BlockDiagonalMask
            Attention mask from build_attention_mask: hits attend only to hits of the same event

        Returns
        -------
        logits : torch.Tensor with shape (number of events, 2)
            Logits for [photon, pi0].
        """
        # node features → transformer → node embeddings → sum pooling → hg → MLP → output

        # g is a graph object
        # tensor of hit position x,y,z
        position = g.ndata["h"][:,1:].contiguous()
        # tensor of hit energy
        energy = g.ndata["h"][:,0].contiguous().view(-1, 1)

        # batch normalization for spatial inputs (energy is not normalized)
        inputs = self.ScaledGooeyBatchNorm2_1(position)
        embedded_inputs = embed_point(inputs) + embed_scalar(energy)
        # scalar channel is not used in this example
        scalars = torch.zeros((inputs.shape[0], 1))

        embedded_inputs = embedded_inputs.unsqueeze(-2).contiguous()

        # Pass data through GATr, _ is the attention weight (ignored)
        embedded_outputs, _ = self.gatr(
            embedded_inputs, scalars = scalars, attention_mask=mask
        )

        # new embedding for each node, assigned to the new vector "h_"
        g.ndata["h_"] = embedded_outputs[:, 0, :].contiguous()

        # sum pooling of all the embeddings
        hg = dgl.sum_nodes(g, "h_").contiguous()

        #Multi-layer perceptron, final decision head of the model
        logits = self.MLP_layer(hg)

        return logits


    def build_attention_mask(self, g):
        """Construct the attention mask from a batched DGL graph.

        Parameters
        ----------
        g : dgl.DGLGraph
            Batched graph, one graph per event.

        Returns
        -------
        attention_mask : xformers.ops.fmha.BlockDiagonalMask
            Block-diagonal attention mask: within each event, each hit can attend to each other
            hit.
        batch_numbers : torch.Tensor
            Index of the event each hit belongs to.
        """
        batch_numbers = obtain_batch_numbers(g)

        return (
            BlockDiagonalMask.from_seqlens(
                torch.bincount(batch_numbers.long()).tolist()
            ),
            batch_numbers,
        )


    def training_step(self, batch, batch_idx):
        # batch = grouping several events
        y = batch[1]        # labels
        batch_g = batch[0]  # graph input data

        # metadata unpacked but not used in training
        _mc_energy, _pi0_angle, _pi0_distance = batch[2], batch[3], batch[4]

        # mask = lets each hit attend only to the hits of its own event (cluster):
        # block diagonal matrix built from the number of hits of each graph in the batch
        mask, batch_numbers = self.build_attention_mask(batch_g)

        # this is the forward step
        model_output = self(batch_g, batch_idx, mask, batch_numbers)

        # loss calculation for BCEWithLogitsLoss
        loss = self.loss_crit(model_output,
                    1.0 * F.one_hot(y.view(-1).long(), num_classes=2))

        acc = torch.mean(1.0 * (model_output.argmax(axis=1) == y.view(-1)))
        self.log('train_loss_step', loss, on_step=True, on_epoch=False, sync_dist=True)
        self.log('train_loss_epoch', loss, on_step=False, on_epoch=True, sync_dist=True)
        self.log('train_acc_step', acc, on_step=True, on_epoch=False, sync_dist=True)
        self.log('train_acc_epoch', acc, on_step=False, on_epoch=True, sync_dist=True)

        del model_output
        return loss


    def validation_step(self, batch, batch_idx):

        self.validation_step_outputs = []
        y = batch[1] #labels
        batch_g = batch[0] # graph input data

        # metadata, not used in loss/forward
        mc_energy    = batch[2]
        pi0_angle    = batch[3]
        pi0_distance = batch[4]

        mask, batch_numbers = self.build_attention_mask(batch_g)

        # forward step
        model_output_val = self(batch_g, 1, mask, batch_numbers)

        # accumulate predictions (all ranks!)
        self.val_logits.append(model_output_val.detach().cpu())
        self.val_labels.append(y.view(-1).detach().cpu())

        #! loss calculation for BCEWithLogitsLoss
        loss = self.loss_crit(model_output_val,
                    1.0 * F.one_hot(y.view(-1).long(), num_classes=2))

        if self.args.predict:
            d = {
                "photon": model_output_val.detach().cpu()[:, 0].view(-1),
                "pi0": model_output_val.detach().cpu()[:, 1].view(-1),
                "labels_true": y.detach().cpu().view(-1),
                # metadata
                "mc_energy":    mc_energy.detach().cpu().view(-1),
                "pi0_angle":    pi0_angle.detach().cpu().view(-1),
                "pi0_distance": pi0_distance.detach().cpu().view(-1),
            }

            df = pd.DataFrame(data=d)
            self.eval_df.append(df)

        acc = torch.mean(1.0 * (model_output_val.argmax(axis=1) == y.view(-1)))
        # Log loss (for epoch-average)
        self.log("loss_val_epoch", loss, on_step=False, on_epoch=True, sync_dist=True)
        # Log accuracy (for epoch-average)
        self.log("accuracy_val", acc, on_step=False, on_epoch=True, sync_dist=True)


        del loss
        del model_output_val

    # hook called at the end of every training epoch
    def on_train_epoch_end(self):
        pass




    def on_train_epoch_start(self):
        self.make_mom_zero()

    def on_validation_epoch_start(self):
        self.make_mom_zero()
        self.eval_df = []

        self.val_labels = []
        self.val_logits = []

    def on_validation_epoch_end(self):
        # if prediction, concatenate all batches and output a file with the logits
        if self.args.predict:
            df_batch1 = pd.concat(self.eval_df)
            # in model-prefix!
            df_batch1.to_pickle(self.args.model_prefix + "/model_output_eval_logits.pt")

        # concatenate different batches
        logits = torch.cat(self.val_logits)     # local
        labels = torch.cat(self.val_labels)     # local


        # gather from all ranks (= processes across different gpus)
        logits = self.all_gather(logits)
        labels = self.all_gather(labels)


        # only rank 0 (the main process) logs metrics
        if self.trainer.is_global_zero:

            # reshape after gather: (world_size, N, num_classes)
            logits = logits.reshape(-1, logits.shape[-1])
            labels = labels.reshape(-1)

            # same score as the C++ inference: sigmoid(logit_pi0 - logit_gamma)
            logit_gamma = logits[:, 0]
            logit_pi0 = logits[:, 1]
            score_pi0 = torch.sigmoid(logit_pi0 - logit_gamma)

            # working point: score > 0.5  <=>  logit_pi0 > logit_gamma
            preds = (score_pi0 > 0.5).long()

            y_truth = labels.detach().cpu().numpy()   # 0 = photon, 1 = pi0
            y_score = score_pi0.detach().cpu().numpy()
            y_preds = preds.detach().cpu().numpy()

            # images logged under the same key every epoch -> step slider in wandb
            epoch = self.current_epoch
            class_names = ["photon", "pi0"]
            log_dict = {"epoch": epoch}

            # confusion matrix, rows normalized to the true class
            counts = np.zeros((2, 2), dtype=np.int64)
            np.add.at(counts, (y_truth.astype(int), y_preds.astype(int)), 1)
            row_sums = counts.sum(axis=1, keepdims=True)
            fractions = np.divide(counts, row_sums, out=np.zeros((2, 2)), where=row_sums > 0)

            fig, ax = plt.subplots(figsize=(5, 5))
            ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{fractions[i, j]:.3f}\n({counts[i, j]})", ha="center", va="center",
                            color="white" if fractions[i, j] > 0.5 else "black")
            ax.set_xticks([0, 1])
            ax.set_xticklabels(class_names)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(class_names)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(f"Confusion matrix (score > 0.5), epoch {epoch}")
            log_dict["confusion_matrix"] = wandb.Image(fig)
            plt.close(fig)

            # ROC/AUC need both classes, otherwise roc_auc_score raises
            if len(np.unique(y_truth)) == 2:
                # pi0 = positive class (label 1)
                fpr, tpr, _ = roc_curve(y_truth, y_score, pos_label=1)
                auc = roc_auc_score(y_truth, y_score)

                fig, ax = plt.subplots(figsize=(6, 6))
                ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.4f}")
                ax.plot([0, 1], [0, 1], "k--", lw=1)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1.02)
                ax.set_xlabel("photon misID rate (fpr)")
                ax.set_ylabel("pi0 efficiency (tpr)")
                ax.set_title(f"ROC pi0 vs photon, epoch {epoch}")
                ax.legend(loc="lower right")
                ax.grid(True, alpha=0.3)
                log_dict["roc_curve"] = wandb.Image(fig)
                log_dict["auc"] = auc
                plt.close(fig)

            # one call per epoch, so ROC and confusion matrix share the same slider step
            wandb.log(log_dict)


    def make_mom_zero(self):
        if self.current_epoch > 1 or self.args.predict:
            print("Making momentum 0")
            self.ScaledGooeyBatchNorm2_1.momentum = 0

    # Optimizer from --optimizer/--start-lr (default Adam), scheduler is ReduceLROnPlateau
    def configure_optimizers(self):
        optimizer = build_optimizer(
            self.args, filter(lambda p: p.requires_grad, self.parameters())
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": ReduceLROnPlateau(optimizer, patience=3),
                "interval": "epoch",
                "monitor": "train_loss_epoch",
                "frequency": 1
                # If "monitor" references validation metrics, then "frequency" should be set to a
                # multiple of "trainer.check_val_every_n_epoch".
            },
        }

# return a tensor with, for every hit of the batched graph, the index (0 ... number of events - 1)
# of the event (= graph, one cluster) it belongs to
def obtain_batch_numbers(g):
    graphs_eval = dgl.unbatch(g)
    number_graphs = len(graphs_eval)
    batch_numbers = []
    for index in range(0, number_graphs):
        gj = graphs_eval[index]
        num_nodes = gj.number_of_nodes()
        batch_numbers.append(index * torch.ones(num_nodes))
        num_nodes = gj.number_of_nodes()
    batch = torch.cat(batch_numbers, dim=0)

    return batch

