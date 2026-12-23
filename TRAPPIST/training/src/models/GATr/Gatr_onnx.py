import os

import torch
import torch.nn as nn
import lightning as L

from src.gatr_v111_onnx.nets.gatr import GATr
from src.gatr_v111_onnx.layers.attention.config import SelfAttentionConfig
from src.gatr_v111_onnx.layers.mlp.config import MLPConfig
from src.gatr_v111_onnx.interface import embed_point, embed_scalar
from src.gatr_v111_onnx.primitives.invariants import compute_inner_product_mask
from src.gatr_v111_onnx.primitives.linear import _compute_pin_equi_linear_basis
from src.gatr_v111_onnx.primitives.attention import _build_dist_basis
from src.models.mlp_readout_layer import MLPReadout


class GATrGammaPi0ClassifierONNX(L.LightningModule):
    """ONNX-exportable version of GATrGammaPi0Classifier (Gatr_gamma_pi0.py), used only for
    the conversion in onnx-conv/.

    It has the same weights as the training model, so a training checkpoint can be loaded
    into it, but it takes the hits of one event as plain tensors instead of a DGL graph and
    uses the ONNX-compatible GATr copy in src/gatr_v111_onnx.
    """

    def __init__(
        self,
        args,
        dev,
    ):
        super().__init__()
        self.strict_loading = False
        # number of GATr blocks: must be the same as in the trained checkpoint
        # (Gatr_gamma_pi0.py uses 8); check_checkpoint_keys() stops the conversion if not
        blocks = 8
        # blocks = 2  # lighter model, e.g. for fast detector optimization campaigns
        hidden_mv_channels = 16
        hidden_s_channels = 16
        self.input_dim = 3
        self.args = args
        self.basis_gp = None
        self.basis_outer = None
        self.pin_basis = None
        self.basis_q = None
        self.basis_k = None
        self.basis_gp_mask = None
        # batch normalization of the hit positions; the attribute name is a checkpoint key
        self.ScaledGooeyBatchNorm2_1 = nn.BatchNorm1d(self.input_dim, momentum=0.1)
        # load_basis is the main difference wrt Gatr_gamma_pi0.py: we load basis for geometric and outer product here to avoid ONNX incompatibility issues
        self.load_basis()
        self.gatr = GATr(
            in_mv_channels=1,
            out_mv_channels=1,
            hidden_mv_channels=hidden_mv_channels,
            in_s_channels=None,
            out_s_channels=None,
            hidden_s_channels=hidden_s_channels,
            num_blocks=blocks,
            attention=SelfAttentionConfig(),
            mlp=MLPConfig(),
            basis_gp=self.basis_gp,
            basis_outer=self.basis_outer,
            basis_pin=self.pin_basis,
            basis_q=self.basis_q,
            basis_k=self.basis_k,
            basis_gp_mask = self.basis_gp_mask,
        )
        # the loss is not used for the conversion, but its class weights are stored in the
        # checkpoint, so it is kept to have exactly the same weights as the training model
        n_pi0_events = 1
        n_gamma_events = 1
        pos_weight = torch.tensor([n_pi0_events/n_gamma_events, n_gamma_events/n_pi0_events], dtype=torch.float32)
        self.loss_crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(dev))
        self.MLP_layer = MLPReadout(16, 2)



    def load_basis(self):

        this_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.abspath(os.path.join(this_dir, "../../../"))

        filename = os.path.join(parent_dir, "gatr_utils/geometric_product.pt")
        sparse_basis = torch.load(filename).to(torch.float32)
        basis = sparse_basis.to_dense()

        device = "cuda" if torch.cuda.is_available() else "cpu"

        self.basis_gp = basis.to(device=device)

        filename = os.path.join(parent_dir, "gatr_utils/outer_product.pt")
        sparse_basis_outer = torch.load(filename).to(torch.float32)
        sparse_basis_outer = sparse_basis_outer.to_dense()
        self.basis_outer = sparse_basis_outer.to(device=device)

        self.pin_basis = _compute_pin_equi_linear_basis(
            device=self.basis_gp.device, dtype=basis.dtype
        )
        self.basis_q, self.basis_k = _build_dist_basis(
            device=self.basis_gp.device, dtype=basis.dtype
        )
        mask = compute_inner_product_mask(self.basis_gp, device=self.basis_gp.device)
        columns = torch.arange(0, 16).to(self.basis_gp.device)
        colums_take = columns[mask.bool()]
        self.basis_gp_mask = colums_take

    def forward(self, position, energy):
        """Forward pass for the hits of one event.

        Parameters
        ----------
        position : torch.Tensor with shape (number of hits, 3)
            Hit positions x, y, z
        energy : torch.Tensor with shape (number of hits, 1)
            Hit energies

        Returns
        -------
        out : torch.Tensor with shape (1, 2)
            Logits for [photon, pi0].
        """
        # hits → transformer → hit embeddings → sum pooling → MLP → output

        # batch normalization for the hit positions (energy is not normalized)
        position = self.ScaledGooeyBatchNorm2_1(position)
        embedded_inputs = embed_point(position) + embed_scalar(energy)

        # scalar channel is not used
        scalars = torch.zeros(
            (position.shape[0], 1),
            device=position.device,
            dtype=position.dtype
        )

        # dim: (num_points, 1, 16)
        embedded_inputs = embedded_inputs.unsqueeze(-2)

        # Pass data through GATr, _ is the attention weight (ignored)
        embedded_outputs, _ = self.gatr(
            embedded_inputs, scalars=scalars)  # (..., num_points, 1, 16)

        # new embedding for each hit, dim: (num_points, 16)
        nodes_output = embedded_outputs[:, 0, :]

        # dim: (1, 16), after sum pooling of all the embeddings
        pooled_output = nodes_output.sum(dim=0, keepdim=True)  # sum pooling over all nodes

        #Multi-layer perceptron, final decision head of the model
        out = self.MLP_layer(pooled_output)

        return out


def check_checkpoint_keys(model, checkpoint_path):
    """Stop if the model and the checkpoint do not have exactly the same weights.

    The model is loaded with strict_loading = False, which silently ignores checkpoint
    weights the model does not have (e.g. a different number of GATr blocks).
    """
    state_dict = torch.load(checkpoint_path, map_location="cpu")["state_dict"]
    result = model.load_state_dict(state_dict, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"Model and checkpoint {checkpoint_path} do not match (is `blocks` in Gatr_onnx.py "
            f"the same as for training?): {len(result.missing_keys)} model weights not in the "
            f"checkpoint, e.g. {result.missing_keys[:3]}; {len(result.unexpected_keys)} checkpoint "
            f"weights not in the model, e.g. {result.unexpected_keys[:3]}"
        )
