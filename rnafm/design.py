# encoding: utf-8
"""Attention-guided sequence optimization -- the third step of the CTL loop
(**prediction -> attribution -> optimization**).

The CTL heads do not only score a sequence, they also say *where* they are looking
(``<target>/attenweight``). This module turns that signal into a search: at each round
the attention weight picks which position to mutate, every allowed replacement codon is
scored by the head itself, and the best variant is carried forward.

    from rnafm.models import build_model
    from rnafm.design import optimize

    model, alphabet = build_model("cds-fm", heads="mRNA-Expression-Ranker")
    traj = optimize(model, alphabet, wt_cds, target="pe-cls", rounds=100)
    print(traj.best_score, traj.n_mutations)

Two knobs carry the comparison reported in the paper:

* ``guide="attention"`` -- sample the position from the CTL attention weight (guided);
  ``guide="uniform"`` -- sample it uniformly (the random-mutation baseline).
* ``vocab="any"`` -- any codon may replace any codon, so the encoded protein may change
  (the heterologous-expression setting); ``vocab="synonymous"`` -- only synonymous
  codons, so the protein is held fixed (the codon-optimization setting);
  ``vocab="profile"`` -- candidates restricted to an MSA-derived codon profile you pass in.

The search is a greedy hill climb: the parent is always among the scored candidates, so
``direction="max"`` never lets the score drop (``"min"`` de-optimizes instead). Defaults
mirror the published runs: one position per round, every allowed codon tried there,
100 rounds, start/stop codons frozen.

``matplotlib`` is imported lazily inside ``plot_trajectories`` so importing this module
stays free of a plotting dependency.
"""
import numpy as np
import torch

from .data.constants import cds2protein

__all__ = ["optimize", "Trajectory", "plot_trajectories",
           "score_sequences", "position_weights", "replacement_table"]

CODON = 3


# ---------------------------------------------------------------------------
# Vocabulary helpers
# ---------------------------------------------------------------------------
def _is_special(alphabet):
    """(V,) bool -- tokens like ``<cls>`` / ``<pad>`` that may never be used as codons."""
    return np.array(["<" in t and ">" in t for t in alphabet.all_toks])


def replacement_table(alphabet, tokens, vocab="any", profile=None):
    """``(L, V)`` bool: may token ``v`` be placed at position ``l``?

    * ``"any"``        -- every real codon (protein may change)
    * ``"synonymous"`` -- only codons encoding the same residue as the current one
    * ``"profile"``    -- only where ``profile[l, v] > 0`` (pass an ``(L, V)`` array)
    """
    toks = alphabet.all_toks
    real = ~_is_special(alphabet)
    table = np.repeat(real[None, :], len(tokens), axis=0)

    if vocab == "any":
        pass
    elif vocab == "synonymous":
        aa = [cds2protein.get(t) for t in toks]
        for pos, tok in enumerate(tokens):
            cur_aa = aa[tok] if tok < len(aa) else None
            if cur_aa is None:                       # special token -> nothing to do
                table[pos] = False
                continue
            table[pos] &= np.array([a == cur_aa for a in aa])
    elif vocab == "profile":
        if profile is None:
            raise ValueError('vocab="profile" needs a `profile` array of shape (L, V)')
        profile = np.asarray(profile, dtype=float)
        if profile.shape != table.shape:
            raise ValueError(f"profile shape {profile.shape} != expected {table.shape}")
        table &= profile > 0
    else:
        raise ValueError(f'unknown vocab {vocab!r} (use "any" / "synonymous" / "profile")')
    return table


def _mutable_positions(alphabet, tokens, fix_flank=2):
    """``(L,)`` bool -- positions the search may touch. Specials are out, and so are the
    first and last ``fix_flank`` token slots, which is what freezes the cls slot and the
    start codon at the 5' end and the stop codon at the 3' end."""
    special = _is_special(alphabet)
    ok = ~special[tokens]
    if fix_flank:
        ok[:fix_flank] = False
        ok[-fix_flank:] = False
    return ok


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_sequences(model, target, tokens, *, name="seq", device=None, batch_size=16,
                    with_attention=False):
    """Run the head over a batch of token rows. Returns ``(scores, attenweight)`` with
    ``scores`` ``(N,)`` and ``attenweight`` ``(N, L)`` (mean over heads, cls-query row)
    or ``None`` when ``with_attention`` is False."""
    tokens = np.atleast_2d(np.asarray(tokens))
    device = device or next(model.parameters()).device
    scores, aws = [], []
    for i in range(0, len(tokens), batch_size):
        chunk = tokens[i:i + batch_size]
        inputs = {"description": [name] * len(chunk),
                  "token": torch.as_tensor(chunk, dtype=torch.int64, device=device)}
        with torch.no_grad():
            out = model(inputs)
        scores.append(out[target].reshape(len(chunk), -1)[:, 0].float().cpu().numpy())
        if with_attention:
            aw = out[f"{target}/attenweight"].mean(dim=1)[:, 0, :]
            aws.append(aw.float().cpu().numpy())
    return np.concatenate(scores), (np.concatenate(aws) if with_attention else None)


def position_weights(model, target, tokens, **kw):
    """CTL attention weight over positions for a single sequence: ``(L,)``."""
    _, aw = score_sequences(model, target, tokens, with_attention=True, **kw)
    return aw[0]


# ---------------------------------------------------------------------------
# Trajectory
# ---------------------------------------------------------------------------
class Trajectory:
    """The record of one optimization run.

    ``records`` is one dict per round: ``round``, ``positions`` (token indices),
    ``codons`` (``[(old, new), ...]``), ``score``, ``improved``, ``n_mutations``
    (cumulative codons differing from the start). ``scores`` includes the starting
    sequence at index 0, so it has ``rounds + 1`` entries.
    """

    def __init__(self, name, start_sequence, start_score, meta=None):
        self.name = name
        self.start_sequence = start_sequence
        self.start_score = float(start_score)
        self.sequences = [start_sequence]
        self.scores = [float(start_score)]
        self.records = []
        self.meta = dict(meta or {})

    def _append(self, sequence, score, **record):
        self.sequences.append(sequence)
        self.scores.append(float(score))
        self.records.append(dict(score=float(score), **record))

    @property
    def best_sequence(self):
        idx = int(np.argmax(self.scores) if self.meta.get("direction", "max") == "max"
                  else np.argmin(self.scores))
        return self.sequences[idx]

    @property
    def best_score(self):
        return max(self.scores) if self.meta.get("direction", "max") == "max" else min(self.scores)

    @property
    def n_mutations(self):
        """Codons in the final sequence that differ from the starting sequence."""
        return _codon_diff(self.start_sequence, self.sequences[-1])

    def sequence_at(self, n_mutations):
        """The first sequence along the trajectory carrying ``n_mutations`` changes
        (how the paper's ``medium7`` reference variant is defined)."""
        for seq in self.sequences:
            if _codon_diff(self.start_sequence, seq) >= n_mutations:
                return seq
        return self.sequences[-1]

    def mutated_positions(self):
        """0-based codon indices that differ between start and final sequence."""
        a, b = self.start_sequence, self.sequences[-1]
        return [i for i in range(len(a) // CODON)
                if a[i * CODON:(i + 1) * CODON] != b[i * CODON:(i + 1) * CODON]]

    def to_fasta(self, path, every=1):
        """Write the trajectory as FASTA (header carries round and score), matching the
        layout of the reference ``*_trajectory_*.fasta`` files."""
        with open(path, "w") as f:
            f.write(f">{self.name} {self.meta.get('target', 'score')}:{self.scores[0]};\n")
            f.write(f"{self.sequences[0]}\n")
            for rec, seq in zip(self.records, self.sequences[1:]):
                if rec["round"] % every:
                    continue
                f.write(f">{self.name}-{rec['round']} "
                        f"{self.meta.get('target', 'score')}:{rec['score']};\n")
                f.write(f"{seq}\n")
        return path


def _codon_diff(a, b):
    return sum(a[i:i + CODON] != b[i:i + CODON] for i in range(0, min(len(a), len(b)), CODON))


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------
def optimize(model, alphabet, sequence, *, target="pe-cls", rounds=100,
             guide="attention", vocab="any", direction="max",
             n_positions=1, n_candidates=None, profile=None,
             fix_flank=2, avoid_repeats=True, seed=0,
             device=None, batch_size=16, name="seq", verbose=True, on_round=None):
    """Iteratively mutate ``sequence`` to maximize (or minimize) the head's score.

    Each round: score the current sequence and read its CTL attention weight, sample
    ``n_positions`` position(s) from that weight, build candidate variants there, score
    them all, and keep the best. The parent is always among the candidates, so the score
    is monotone.

    Args:
        model, alphabet: from ``build_model("cds-fm", heads=...)``. The head must be a CTL
            head, i.e. it must emit ``<target>/attenweight``.
        sequence: the starting CDS (A/C/G/U, length a multiple of 3).
        target: the head's output key, e.g. ``"pe-cls"`` (expression) or ``"r-mrs"``.
        rounds: optimization rounds (the published runs use 100).
        guide: ``"attention"`` (CTL-guided) or ``"uniform"`` (random baseline).
        vocab: ``"any"`` / ``"synonymous"`` / ``"profile"`` -- see ``replacement_table``.
        direction: ``"max"`` to optimize, ``"min"`` to de-optimize.
        n_positions: positions mutated per round (1 in the published runs).
        n_candidates: how many variants to score per round. ``None`` (default, and only
            valid for ``n_positions=1``) scores *every* allowed codon at the chosen
            position -- an exhaustive single-position scan.
        profile: ``(L, V)`` array, required for ``vocab="profile"``.
        fix_flank: token slots frozen at each end (2 keeps the start and stop codons).
        avoid_repeats: don't retry a (position, codon) pair already scored; the tabu list
            resets when it would otherwise leave nothing to try. Note that a position
            already visited keeps exactly one untried codon -- the one it carried at the
            time, which was excluded then as "current" -- so such a position can come up
            again with reverting as its only option, and that round scores one candidate
            and changes nothing. The reference implementation behaves the same way.
        on_round: optional ``fn(trajectory, record)`` callback, called each round.

    Returns:
        A :class:`Trajectory`.
    """
    if guide not in ("attention", "uniform"):
        raise ValueError(f'guide must be "attention" or "uniform", got {guide!r}')
    if direction not in ("max", "min"):
        raise ValueError(f'direction must be "max" or "min", got {direction!r}')
    if n_candidates is None and n_positions != 1:
        raise ValueError("n_candidates=None (exhaustive scan) only works with n_positions=1; "
                         "pass an explicit n_candidates for multi-position rounds")
    if len(sequence) % CODON:
        raise ValueError(f"sequence length {len(sequence)} is not a multiple of {CODON}")

    model.eval()
    device = device or next(model.parameters()).device
    rng = np.random.default_rng(seed)
    # a re-scored parent can differ from its stored score by ~1e-7 (batched matmuls are
    # not bit-identical), so "improved" needs a tolerance or every round looks improved
    tol = 1e-5
    better = ((lambda cand, cur: cand > cur + tol) if direction == "max"
              else (lambda cand, cur: cand < cur - tol))
    pick = np.argmax if direction == "max" else np.argmin

    _, _, token = alphabet.get_batch_converter()([(name, sequence)], CODON)
    cur_tokens = token[0].cpu().numpy().copy()
    length = len(cur_tokens)
    vocab_size = len(alphabet.all_toks)

    codon_of = dict(enumerate(alphabet.all_toks))
    special = _is_special(alphabet)
    # specials (cls/pad/...) carry no nucleotides, so they drop out of the string form
    to_seq = lambda toks: "".join(codon_of[int(t)] for t in toks if not special[int(t)])
    mutable = _mutable_positions(alphabet, cur_tokens, fix_flank)
    tried = np.zeros((length, vocab_size), dtype=bool)

    cur_score, aw = score_sequences(model, target, cur_tokens[None], name=name, device=device,
                                    batch_size=batch_size, with_attention=True)
    cur_score = float(cur_score[0])
    traj = Trajectory(name, sequence, cur_score,
                      meta=dict(target=target, guide=guide, vocab=vocab, direction=direction,
                                n_positions=n_positions, rounds=rounds, seed=seed))
    if verbose:
        print(f"[{name}] start {target} = {cur_score:+.4f}   "
              f"(guide={guide}, vocab={vocab}, direction={direction})")

    for rnd in range(1, rounds + 1):
        allowed = replacement_table(alphabet, cur_tokens, vocab, profile)
        allowed[np.arange(length), cur_tokens] = False        # a replacement must change something
        allowed &= mutable[:, None]
        if avoid_repeats:
            free = allowed & ~tried
            if not free.any():                                 # tabu list exhausted -> reset
                tried[:] = False
                free = allowed
            allowed = free
        open_pos = allowed.any(axis=1)
        if not open_pos.any():
            if verbose:
                print(f"  round {rnd}: no mutable position left, stopping")
            break

        weights = aw[0].astype(float) if guide == "attention" else np.ones(length)
        weights = np.clip(weights, 0, None) * open_pos
        if weights.sum() <= 0:                                 # attention is zero where we may act
            weights = open_pos.astype(float)
        weights /= weights.sum()

        k = min(n_positions, int(open_pos.sum()))
        positions = rng.choice(length, size=k, replace=False, p=weights)

        # --- build candidates (row 0 is the parent, so the score cannot drop) ---
        cand = [cur_tokens.copy()]
        if n_candidates is None:                               # exhaustive scan at one position
            pos = int(positions[0])
            for tok in np.flatnonzero(allowed[pos]):
                row = cur_tokens.copy()
                row[pos] = tok
                cand.append(row)
        else:
            for _ in range(max(1, n_candidates - 1)):
                row = cur_tokens.copy()
                for pos in positions:
                    choices = np.flatnonzero(allowed[pos])
                    if len(choices):
                        row[int(pos)] = int(rng.choice(choices))
                cand.append(row)
        cand = np.stack(cand)
        if avoid_repeats:
            for row in cand[1:]:
                changed = np.flatnonzero(row != cur_tokens)
                tried[changed, row[changed]] = True

        scores, aws = score_sequences(model, target, cand, name=name, device=device,
                                      batch_size=batch_size, with_attention=True)
        best = int(pick(scores))
        improved = better(scores[best], cur_score)

        new_tokens = cand[best].copy()
        changed = np.flatnonzero(new_tokens != cur_tokens)
        codons = [(codon_of.get(int(cur_tokens[p]), "?"), codon_of.get(int(new_tokens[p]), "?"))
                  for p in changed]
        cur_tokens, cur_score = new_tokens, float(scores[best])
        aw = aws[best:best + 1]

        seq = to_seq(cur_tokens)
        record = dict(round=rnd, positions=[int(p) for p in positions],
                      changed=[int(p) for p in changed], codons=codons,
                      improved=bool(improved), n_candidates=len(cand) - 1,
                      n_mutations=_codon_diff(sequence, seq))
        traj._append(seq, cur_score, **record)
        if verbose:
            mark = "*" if improved else " "
            where = ",".join(str(p) for p in record["changed"]) or "-"
            print(f"  round {rnd:>3}{mark} pos {where:>12}  {target} = {cur_score:+.4f}"
                  f"   ({record['n_mutations']} mut, {len(cand) - 1} scored)")
        if on_round is not None:
            on_round(traj, record)

    if verbose:
        print(f"[{name}] final {target} = {traj.scores[-1]:+.4f} "
              f"(start {traj.start_score:+.4f}, {traj.n_mutations} codons changed)")
    return traj


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def plot_trajectories(runs, *, name="optimization", target="score", save_path=None,
                      xaxis="round", reference=None):
    """Plot one curve per run. ``runs`` maps a label to a :class:`Trajectory`.

    ``xaxis="round"`` plots score against optimization round, ``"mutations"`` against the
    number of codons changed (which is how guided and random searches are compared at
    equal mutational cost). ``reference`` optionally maps a label to a horizontal line.
    Returns the saved PNG path.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = ["#C44E52", "#4C72B0", "#55A868", "#8172B2", "#CCB974"]
    for i, (label, traj) in enumerate(runs.items()):
        y = traj.scores
        x = (range(len(y)) if xaxis == "round"
             else [0] + [r["n_mutations"] for r in traj.records])
        ax.plot(list(x), y, label=label, color=colors[i % len(colors)], lw=1.8)
    for i, (label, value) in enumerate((reference or {}).items()):
        ax.axhline(value, ls="--", lw=1.2, color="#888888")
        ax.annotate(f"{label} ({value:+.2f})", xy=(0.99, value), xycoords=("axes fraction", "data"),
                    ha="right", va="bottom", fontsize=8, color="#555555")
    ax.set_xlabel("optimization round" if xaxis == "round" else "codons changed vs start")
    ax.set_ylabel(f"predicted {target}")
    ax.set_title(name)
    # curves climb from the lower left, and the reference labels sit top-right
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_path = save_path or f"{name}_trajectory.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
