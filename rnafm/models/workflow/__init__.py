# encoding: utf-8
"""The CTL workflow: **prediction -> attribution -> optimization**.

One module per step of the loop the paper defines. Each step builds on the one before it,
and the imports run the same way (``optimization`` -> ``attribution`` -> ``prediction``) --
if a module ever needs to import *backwards*, something is in the wrong file.

  * :mod:`.prediction`   -- score a batch of tokenised sequences with the head.
  * :mod:`.attribution`  -- read out where the head looks (``attenweight``) and what
    drives its score (``attribution``), and plot them.
  * :mod:`.motif`        -- the same attribution, folded over a *set* of sequences into a
    weighted motif matrix and drawn as a sequence logo.
  * :mod:`.optimization` -- turn the attention weight into a search over sequences.

These take token arrays and an explicit ``target``. The convenient forms, which take
sequence strings and tokenise for you, are methods on the model itself::

    model, _ = build_model("cds-fm", heads="mRNA-Expression-Ranker")
    model.predict(cds)
    model.attribute(cds)
    model.optimize(cds, rounds=100)
"""
from .prediction import score_sequences                                    # noqa: F401
from .attribution import (interpret_ctl, position_weights,                 # noqa: F401
                          plot_interpretability)
from .motif import (weighted_motif, frequency_motif, plot_motif_logo,      # noqa: F401
                    score_with_motif)
from .optimization import (optimize, Trajectory, plot_trajectories,        # noqa: F401
                           replacement_table)

__all__ = ["score_sequences",
           "interpret_ctl", "position_weights", "plot_interpretability",
           "weighted_motif", "frequency_motif", "plot_motif_logo", "score_with_motif",
           "optimize", "Trajectory", "plot_trajectories", "replacement_table"]
