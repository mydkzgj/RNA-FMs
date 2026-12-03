# encoding: utf-8
"""Cohort-level attribution: **weighted motifs**.

:mod:`.attribution` explains *one* sequence. This module answers the next question --
what does the head look at across a whole *set* of sequences? -- by folding each
sequence's attribution onto its own bases and averaging position by position. The result
is an ``(L, 4)`` matrix that draws as a sequence logo, which is how the paper's motif
panels are made.

**What the letter heights mean.** This is NOT a sequence logo in the usual sense: the
y-axis is not bits and not information content, it is attribution. With the default
``reduce="mean"`` a cell is

    freq(base at this position) x mean(attribution | the sequences carrying that base)

so a tall letter can mean "this base is conserved here", or "this base drives the score
where it occurs", or both. ``reduce="present"`` divides by the number of sequences that
actually carry the base instead, which separates the two: it is the mean attribution of
that base, with conservation dropped. ``frequency_motif`` gives the plain
base-composition matrix, the baseline logo the weighted one is read against.

Signed attribution averages to negative values where the head is pushed *down*, and
``logomaker`` draws those below the axis. ``signed=False`` takes ``abs`` first, which
answers "how much does this position matter" rather than "which way does it push".

A codon model's attribution has one value per codon, not per base. ``per_codon``
spreads each codon's value across its three bases, so every base of a codon carries the
whole codon's attribution (the codon's total is therefore 3x its attribution -- constant
across positions, so it cancels in any within-matrix comparison, but not against a
per-base model like RNA-FM).

::

    from rnafm.models.workflow.motif import weighted_motif, plot_motif_logo

    attrs = [model.attribute(s)[2] for s in sequences]
    matrix = weighted_motif(sequences, attrs, region=(0, 30))
    plot_motif_logo(matrix, region_start=1, save_path="motif_1-30.pdf")
"""
import numpy as np

__all__ = ["BASES", "weighted_motif", "frequency_motif", "cohort_attention",
           "per_base_values", "plot_motif_logo", "score_with_motif"]

BASES = ("A", "C", "G", "U")          # fixed column order of every matrix here


def _clean(sequence):
    return str(sequence).upper().replace("T", "U")


def _to_np(values):
    """A torch tensor (``attribute`` returns them, on whatever device the model is on),
    a numpy array, or a plain sequence -> a numpy array."""
    if hasattr(values, "detach"):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def per_base_values(attribution, n_bases, per_codon=True):
    """One attribution value per base of the sequence, as a float array ``(n_bases,)``.

    Accepts what :meth:`~rnafm.models.base.BaseModel.attribute` returns -- a per-token
    array whose slot 0 is the cls token -- as well as a bare per-codon or per-base array.
    The special-token offset is resolved by *length*, never by a hard-coded column index,
    so a model with a different number of flanking tokens does not silently shift the
    whole motif by one position.
    """
    a = _to_np(attribution).astype(float).ravel()
    n_codons = n_bases // 3 if n_bases % 3 == 0 else 0

    # the layout asked for first, then the other one -- the lengths disambiguate
    layouts = [(n_codons, True), (n_bases, False)]
    if not per_codon or not n_codons:
        layouts.reverse()

    # (leading, trailing) special slots, most likely first: one extra value is read as
    # the leading cls slot (which is where `attribute` puts it), never as a trailing one.
    paddings = ((0, 0), (1, 0), (1, 1), (0, 1))

    for width, codonwise in layouts:
        if not width:
            continue
        for lead, trail in paddings:
            if len(a) == width + lead + trail:
                core = a[lead:len(a) - trail] if trail else a[lead:]
                return np.repeat(core, 3) if codonwise else core
    raise ValueError(
        f"attribution of length {len(a)} does not line up with a {n_bases}-base "
        f"sequence ({n_codons} codons); expected "
        f"{n_codons if per_codon else n_bases} values, optionally plus a cls and/or eos "
        f"slot. Pass per_codon=False for a per-base model.")


def _region(start_end, n_bases):
    if start_end is None:
        return 0, n_bases
    start, end = int(start_end[0]), int(start_end[1])
    if not 0 <= start < end <= n_bases:
        raise ValueError(f"region {(start, end)} is outside a {n_bases}-base sequence")
    return start, end


def weighted_motif(sequences, attributions, *, region=None, per_codon=True,
                   signed=True, reduce="mean"):
    """Attribution-weighted motif matrix ``(L, 4)``, columns ordered ``A, C, G, U``.

    ``sequences``    -- the cohort, as nucleotide strings (``T`` is read as ``U``). They
                        must all cover ``region``; they need not be the same length.
    ``attributions`` -- one attribution array per sequence, in the same order. Per codon
                        (``per_codon=True``, the default for a codon model such as
                        CDS-FM) or per base. A leading cls slot and a trailing eos slot
                        are detected and dropped.
    ``region``       -- ``(start, end)`` in **base** coordinates, 0-based and
                        end-exclusive; ``None`` uses the whole (shortest) sequence.
    ``signed``       -- keep the sign of the attribution (``False`` takes ``abs`` first).
    ``reduce``       -- ``"mean"`` divides each cell by the cohort size, so the cell
                        carries frequency x mean attribution (this is what the paper's
                        panels show); ``"present"`` divides by the number of sequences
                        carrying that base, giving its mean attribution alone;
                        ``"sum"`` leaves the total.

    See the module docstring for what the resulting letter heights do and do not mean.
    """
    if reduce not in ("mean", "present", "sum"):
        raise ValueError(f'reduce must be "mean", "present" or "sum", got {reduce!r}')
    seqs = [_clean(s) for s in sequences]
    if len(seqs) != len(attributions):
        raise ValueError(f"{len(seqs)} sequences but {len(attributions)} attribution "
                         f"arrays")
    if not seqs:
        raise ValueError("no sequences")

    start, end = _region(region, min(len(s) for s in seqs))
    width = end - start
    total = np.zeros((width, len(BASES)))
    present = np.zeros((width, len(BASES)))
    col = {b: i for i, b in enumerate(BASES)}

    for seq, attribution in zip(seqs, attributions):
        a = per_base_values(attribution, len(seq), per_codon=per_codon)
        if not signed:
            a = np.abs(a)
        for pos in range(width):
            base = seq[start + pos]
            if base not in col:                      # N, gap, anything else: skipped
                continue
            total[pos, col[base]] += a[start + pos]
            present[pos, col[base]] += 1

    if reduce == "sum":
        return total
    if reduce == "mean":
        return total / len(seqs)
    return np.divide(total, present, out=np.zeros_like(total), where=present > 0)


def frequency_motif(sequences, *, region=None):
    """Plain base-composition matrix ``(L, 4)``: the fraction of the cohort carrying each
    base at each position. The baseline logo an attribution-weighted motif is read
    against, and the matrix :func:`score_with_motif` scores against in log-odds mode.
    """
    seqs = [_clean(s) for s in sequences]
    if not seqs:
        raise ValueError("no sequences")
    start, end = _region(region, min(len(s) for s in seqs))
    out = np.zeros((end - start, len(BASES)))
    col = {b: i for i, b in enumerate(BASES)}
    for seq in seqs:
        for pos in range(end - start):
            base = seq[start + pos]
            if base in col:
                out[pos, col[base]] += 1
    return out / len(seqs)


def cohort_attention(sequences, attenweights, *, region=None, per_codon=True):
    """Cohort-mean attention weight over ``region``, one value per base: ``(L,)``.

    The companion of :func:`weighted_motif` -- it takes the ``attenweight`` arrays from
    the same :meth:`~rnafm.models.base.BaseModel.attribute` calls and gives the curve
    :func:`plot_motif_logo` overlays on the logo, already sliced to the motif's region.
    """
    seqs = [_clean(s) for s in sequences]
    if len(seqs) != len(attenweights):
        raise ValueError(f"{len(seqs)} sequences but {len(attenweights)} attention "
                         f"arrays")
    start, end = _region(region, min(len(s) for s in seqs))
    rows = [per_base_values(w, len(s), per_codon=per_codon)[start:end]
            for w, s in zip(attenweights, seqs)]
    return np.mean(np.stack(rows), axis=0)


def plot_motif_logo(matrix, *, attention=None, net=True, region_start=1, name=None,
                    colors=None, figsize=None, save_path=None, **logo_kwargs):
    """Draw a motif matrix as a sequence logo; returns the saved path.

    ``matrix``    -- ``(L, 4)`` from :func:`weighted_motif` or :func:`frequency_motif`.
    ``attention`` -- optional ``(L,)`` attention weight over the same region, drawn in a
                     separate track above the logo, sharing the x axis. It gets its own
                     panel rather than a twin y axis on purpose: two scales in one frame
                     put the curve's zero somewhere other than the logo's, so a position
                     with near-zero attention draws *below* the logo baseline and reads as
                     a negative weight, which attention never is. The track is scaled to
                     this region's own values, so a large value outside it -- the cls slot
                     above all -- cannot flatten it. Pass ``None`` for the logo alone.
    ``net``       -- draw an attribution track: the row sum of ``matrix``, i.e. the
                     cohort's mean attribution at that position once the rewarded and
                     penalised bases cancel. The logo below splits that same total
                     between the bases but stacks the negative ones downward, so the
                     total is the one thing a stacked logo does not show -- which is why
                     the logo's own y label is dropped when this track is drawn, rather
                     than naming the same units twice. Each track gets its own panel,
                     never a second y axis.
    ``region_start`` -- the 1-based coordinate of the first column, for the x labels.

    Needs ``logomaker`` (``pip install logomaker``); it is imported here rather than at
    module import so the rest of the module works without it.
    """
    try:
        import logomaker
    except ImportError as exc:                       # pragma: no cover
        raise ImportError("plot_motif_logo needs logomaker -- pip install logomaker; "
                          "weighted_motif() itself has no such dependency") from exc
    import matplotlib
    matplotlib.use("Agg")                            # headless: save to file
    import matplotlib.pyplot as plt
    import pandas as pd

    matrix = _to_np(matrix).astype(float)
    if matrix.ndim != 2 or matrix.shape[1] != len(BASES):
        raise ValueError(f"matrix must be (L, 4) in {BASES} order, got {matrix.shape}")
    length = matrix.shape[0]
    frame = pd.DataFrame(matrix, columns=list(BASES))
    frame.index = np.arange(length)

    plt.rcParams["pdf.fonttype"] = 42                # keep the text editable in the PDF
    plt.rcParams["ps.fonttype"] = 42
    weight = None
    if attention is not None:
        weight = _to_np(attention).astype(float).ravel()
        if len(weight) != length:
            raise ValueError(f"attention has {len(weight)} values but the matrix covers "
                             f"{length} positions -- slice it to the same region")

    # one panel per track, stacked over the logo and sharing its x axis. Never a second
    # y axis on the logo: two scales in one frame misplace one of the two zeros.
    tracks = []
    if weight is not None:                       # where the head looks, then ...
        tracks.append(("attention", weight, "#4C72B0", False))
    if net:                                      # ... what that comes to, over the logo
        tracks.append(("attribution", matrix.sum(axis=1), "#9B5DE5", True))

    width = max(7.0, length * 0.38)
    if not tracks:
        fig, ax = plt.subplots(figsize=figsize or (width, 2.6), constrained_layout=True)
        panels = []
    else:
        heights = [1.15] * len(tracks) + [3]
        fig, axes = plt.subplots(
            len(tracks) + 1, 1, sharex=True, gridspec_kw={"height_ratios": heights},
            figsize=figsize or (width, 2.6 + 0.8 * len(tracks)),
            constrained_layout=True)
        panels, ax = list(axes[:-1]), axes[-1]
    for panel, (label, values, color, signed_track) in zip(panels, tracks):
        panel.fill_between(np.arange(length), values, color=color, alpha=0.25, step="mid")
        panel.plot(np.arange(length), values, color=color, lw=2, drawstyle="steps-mid")
        if signed_track:
            reach = float(np.nanmax(np.abs(values))) or 1.0
            panel.set_ylim(-reach * 1.12, reach * 1.12)
            panel.axhline(0, color="#444444", lw=0.8)
        else:
            panel.set_ylim(0, float(np.nanmax(values)) * 1.08 or 1.0)
        panel.set_ylabel(label, color=color, fontsize=9)
        panel.tick_params(axis="y", colors=color)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
    logomaker.Logo(frame, ax=ax, shade_below=0, fade_below=0.6,
                   color_scheme=colors, **logo_kwargs)

    ticks = np.unique([0, (length - 1) // 2, length - 1])
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(region_start + t) for t in ticks])
    # NOT "bits": a Schneider logo's y axis is information content, and logomaker's
    # "weight" matrix type means log-odds. This is neither -- it is mean attribution in
    # the head's own units, split between the bases of each column.
    ax.set_ylabel("attribution per base" if net else "attribution")
    ax.set_xlabel("position (nt)")
    ax.spines["top"].set_visible(False)
    if name:
        (panels[0] if panels else ax).set_title(name)

    fig.align_ylabels([*panels, ax])             # one left edge for the y tick columns
    save_path = save_path or f"{name or 'motif'}_logo.pdf"
    fig.savefig(save_path, dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return save_path


def score_with_motif(matrix, sequence, *, background=None, mode="log_odds"):
    """Score one sequence against a motif matrix. ``sequence`` must be as long as the
    matrix (slice it to the motif's region first).

    ``mode="log_odds"`` (the default) is the standard PWM score, ``sum log2(p / b)`` over
    the positions, with ``background`` defaulting to uniform 0.25. It needs a *frequency*
    matrix -- :func:`frequency_motif`, or a row-normalised one -- and raises on a matrix
    that is not one, since log-odds of an attribution is meaningless.

    ``mode="match"`` instead sums the matrix entries of the sequence's own bases,
    ignoring ``background``. That is what the figure script
    (``eval_motif.score_sequence_with_pwm``) computes -- its ``log2(p / b)`` line is
    commented out -- so use this mode, not the default, to reproduce those rankings. The
    two can order the same cohort differently, so a ranking is only reproducible against
    the mode it was made with. (On a cohort whose window is identical in every sequence
    -- a single-site variant fold, say -- both scores are constant and neither ranks
    anything.)
    """
    if mode not in ("log_odds", "match"):
        raise ValueError(f'mode must be "log_odds" or "match", got {mode!r}')
    matrix = _to_np(matrix).astype(float)
    if matrix.ndim != 2 or matrix.shape[1] != len(BASES):
        raise ValueError(f"matrix must be (L, 4) in {BASES} order, got {matrix.shape}")
    seq = _clean(sequence)
    if len(seq) != matrix.shape[0]:
        raise ValueError(f"sequence has {len(seq)} bases but the matrix covers "
                         f"{matrix.shape[0]} positions")
    col = {b: i for i, b in enumerate(BASES)}

    if mode == "log_odds":
        sums = matrix.sum(axis=1)
        if matrix.min() < 0 or not np.allclose(sums, 1.0, atol=1e-6):
            raise ValueError('mode="log_odds" needs a frequency matrix (non-negative '
                             'rows summing to 1); this one does not qualify, so its '
                             'log-odds would be meaningless. Use frequency_motif(), or '
                             'mode="match" to score an attribution matrix.')
        bg = np.full(len(BASES), 1 / len(BASES)) if background is None \
            else np.asarray(background, dtype=float)
        if not np.isclose(bg.sum(), 1.0):
            raise ValueError("background frequencies must sum to 1")
        total = 0.0
        for pos, base in enumerate(seq):
            if base not in col:
                raise ValueError(f"invalid base {base!r} at position {pos}")
            total += float(np.log2(max(matrix[pos, col[base]], 1e-9) / bg[col[base]]))
        return total

    total = 0.0
    for pos, base in enumerate(seq):
        if base not in col:
            raise ValueError(f"invalid base {base!r} at position {pos}")
        total += float(matrix[pos, col[base]])
    return total
