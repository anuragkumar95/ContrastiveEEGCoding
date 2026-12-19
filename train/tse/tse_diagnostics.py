"""
Per-epoch plots of the TSE stage, mixed into the TSETrainer: fixed-trial cross-attention maps, the EEG-control scatter
(output vs attended / interferer SI-SDR per EEG mode) and the pair-head density. Images go to <out_dir>/<folder>/ and to wandb.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tse_utils import attention_figure, build_map_set, neurospex_attention_figure, pair_density_figure


class TSEDiagnostics:
    """Mixin: plots computed after every evaluation epoch (rank 0 only)."""

    def _build_map_sets(self):
        """Pick the fixed attention-map trial of every (split, dataset) once, seeded, so it is identical at every epoch (rank 0)."""
        a = self.cfg.attn_map
        self.map_sets = {}
        if not (a.enabled and self.main and (self.cfg.arch == "neurospex" or (self.cfg.arch == "TRACE" and self.cfg.model.fusion == "cross_attn"))):   # TRACE with FiLM / linear fusion, and M3ANet, have no attention to plot
            return
        for i, sp in enumerate(s for s in ("val", "test") if s in self.eval_sets):
            for j, n in enumerate(self.split_names[sp]):
                ds = self.cfg.build_dataset(self.enc, sp, only=[n])
                self.map_sets[(sp, n)] = build_map_set(ds, a.n_windows, a.seed, 100 * i + j)
                print("attention-map trial |", n, "|", self.map_sets[(sp, n)]["info"], flush=True)

    def attention_maps(self, epoch):
        """Save and log the cross-attention map of every fixed trial.
        ARGS
           epoch : 0-based epoch index, int
        """
        for (sp, n), ms in self.map_sets.items():
            with self._eval_mode():
                plot = neurospex_attention_figure if self.cfg.arch == "neurospex" else attention_figure
                fig = plot(self.model, ms, self.device, f"{n} | {ms['info']}  |  epoch {epoch}")
            os.makedirs(os.path.join(self.cfg.train.out_dir, "attn_maps"), exist_ok=True)
            png = os.path.join(self.cfg.train.out_dir, "attn_maps", f"{sp}_{n}_epoch{epoch:03d}.png")
            fig.savefig(png, dpi=self.fig_dpi)
            plt.close(fig)
            self.log_image(sp, f"{n}/attn_map", png, epoch)

    def split_figures(self, split, epoch, ctrl, dens):
        """Log the pair-head density and the EEG-control scatter of one evaluated split (rank 0).
        ARGS
           split : val | test | train_eval, str
           epoch : 0-based epoch index, int
           ctrl  : {dataset: {mode: {sisdr_att, sisdr_int, sisdr_mix: per-window arrays}}} of this epoch, dict (empty = no controls run)
           dens  : {dataset: {real, unpaired: pair logits}} of this epoch, dict (empty = no pair head)
        """
        if not self.main:
            return
        if dens and self.wandb is not None:                       # the density is only logged to wandb
            fig = pair_density_figure(dens, f"epoch {epoch} | {split}", split)
            self.log_figure(split, "pair_p_density", fig, epoch)
            plt.close(fig)
        if ctrl:
            from eval_tse import controls_figure                  # lazy: eval_tse imports the helpers of this stage
            modes = [m for m in self.control_modes if all(m in v for v in ctrl.values())]
            hop = self.eval_sets[split][0].ds.hop_s
            gate = (" | hard gate" if self.cfg.model.eval_hard_gate else " | soft gate") if self.pair_mode else ""
            fig = controls_figure(ctrl, split, modes, f"epoch {epoch} | seg {self.enc.data.seg_s:g}s, hop {hop}{gate} | the run's val / test windows")
            os.makedirs(os.path.join(self.cfg.train.out_dir, "controls"), exist_ok=True)
            png = os.path.join(self.cfg.train.out_dir, "controls", f"{split}_epoch{epoch:03d}.png")
            fig.savefig(png, dpi=self.fig_dpi)
            plt.close(fig)
            self.log_image(split, "scatter_controls", png, epoch)
