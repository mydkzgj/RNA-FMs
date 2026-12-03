# encoding: utf-8
"""Attention-guided sequence optimization -- the third step of the CTL loop
(**prediction -> attribution -> optimization**).

The CTL heads do not only score a sequence, they also say *where* they are looking
(``<target>/attenweight``). This module turns that signal into a search: at each round
the attention weight picks a handful of positions to mutate, a batch of variants is
drawn over those positions, the head itself scores them all, and the best is carried
forward.

    from rnafm.models import build_model

    model, _ = build_model("cds-fm", heads="mRNA-Expression-Ranker")
    traj = model.optimize(wt_cds, rounds=100)          # the convenient form
    print(traj.best_score, traj.n_mutations)

Two knobs carry the comparison reported in the paper:

* ``guide="attention"`` -- sample the position from the CTL attention weight (guided);
  ``guide="uniform"`` -- sample it uniformly (the random-mutation baseline);
  ``guide="smooth"`` -- start attention-heavy and cosine-anneal toward uniform, which
  explores more as the search goes on.
* ``vocab="any"`` -- any codon may replace any codon, so the encoded protein may change
  (the heterologous-expression setting); ``vocab="synonymous"`` -- only synonymous
  codons, so the protein is held fixed (the codon-optimization setting);
  ``vocab="profile"`` -- candidates restricted to an MSA-derived codon profile you pass in.

The search is a greedy hill climb: the parent is always among the scored candidates, so
``direction="max"`` never lets the score drop (``"min"`` de-optimizes instead). Start and
stop codons are frozen.

How wide each round searches is the single biggest factor in how far a run gets, and the
two published runs do **not** agree on it, so there is no one "paper setting":

* MPEPE (protein expression) mutates **one** position per round and tries every codon
  there -- ``n_positions=1, n_candidates=None``, which is the default here. Its published
  trajectory accumulates 1 mutation per accepted round (76 over 100 rounds).
* iCodon (mRNA stability) redraws **ten** positions at once and keeps the best of 64 --
  ``n_positions=10, n_candidates=64``. Its published trajectory moves in jumps of 3-8
  mutations (134 over 50 rounds) and climbs far faster per round, because re-drawing a
  group of positions together reaches combinations that one-at-a-time hill climbing
  cannot. Note the jumps are 3-8 and not a flat 10 because a redrawn position may come
  back unchanged (``allow_unchanged``), which lets one batch of candidates span the
  1- through 10-mutation neighbourhoods instead of only the widest one. That detail is
  worth 0.12 ``r-mrs`` here, so it is not cosmetic.

So pass the breadth that matches what you are reproducing; the default is the narrower,
more interpretable scan.

``matplotlib`` is imported lazily inside ``plot_trajectories`` so importing this module
stays free of a plotting dependency.
"""
import numpy as np
import torch

from rnafm.data.constants import cds2protein

from .prediction import score_sequences

__all__ = ["optimize", "Trajectory", "plot_trajectories", "replacement_table"]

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
            # a special token has no residue, and a stop codon is left alone rather than
            # swapped for another stop -- the reference's synonym table has no stop group
            # at all, so a stop position is simply never mutable there
            if cur_aa is None or cur_aa == "</s>":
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


def _smooth_lambda(t, max_rounds, start=0.9, end=0.1):
    """Cosine-anneal the attention/uniform mix: ``start`` on the first round down to
    ``end`` on the last. Mirrors the reference implementation's ``update_lambda``."""
    if max_rounds <= 0:
        return start
    return end + 0.5 * (start - end) * (1.0 + np.cos(t * np.pi / max_rounds))


def _codon_diff(a, b):
    return sum(a[i:i + CODON] != b[i:i + CODON] for i in range(0, min(len(a), len(b)), CODON))


# ---------------------------------------------------------------------------
# Proposal samplers
# ---------------------------------------------------------------------------
# A round's proposal step is "given the current sequence, a position weight and the tabu
# state, return a batch of candidates". Two samplers implement it. They agree on what is
# allowed and on the distributions they draw from, and differ only in the *order* in
# which they consume the random stream -- which is enough to send two runs down different
# trajectories, so the choice is not cosmetic. Both take the same keyword set and ignore
# what they do not need; both mutate ``state`` in place and return ``(cand, mutated)``
# with the parent in row 0, or ``None`` when nothing is left to try.


def _propose_reference(rng, *, cur_tokens, tok_weights, mutable, pos_weights, state,
                       n_positions, n_candidates, pos_min, pos_max, keep_self=True, **_):
    """Line-by-line transcription of ESM-GeneralSeq ``engine/designer.py:mutate_inputs``.

    Kept deliberately faithful to that function's *draw sequence*, not just its
    distributions, so a run here can be compared against the published trajectories
    directly instead of only in distribution. Two draws in here are redundant and are
    marked as such -- they are retained because removing them shifts the random stream.
    """
    if n_candidates is None:
        raise ValueError('sampler="reference" needs an explicit n_candidates '
                         "(the reference always scores a fixed-size batch)")
    vocab_size = tok_weights.shape[1]
    # designer.py:552 -- replacement is off only in the strict single-position case
    sample_replace_flag = not (pos_min == 1 and pos_max == 1)

    # 1. valid mask: tok weights & pos weights & default (specials, flanks) & ~tabu
    tok_vmask = tok_weights > 0
    pos_vmask = (pos_weights > 0)[:, None]
    vmask = tok_vmask & pos_vmask & mutable[:, None] & (~state)
    if not vmask.any():                                  # designer.py:633 -- reset tabu
        state[:] = False
        vmask = tok_vmask & pos_vmask & mutable[:, None] & (~state)
        if not vmask.any():
            return None
    pos_vmask_1d = vmask.sum(-1) > 0

    # 2. adjust weights -- renormalize over what survived the mask
    tw = tok_weights * vmask
    tw = tw / np.clip(tw.sum(-1, keepdims=True), 1e-12, None)
    pw = pos_weights * pos_vmask_1d
    pw_sum = pw.sum()
    pw = pw / (1e-12 if pw_sum == 0 else pw_sum)

    valid_idc = np.flatnonzero(pos_vmask_1d)
    p_weight = pw[pos_vmask_1d]

    # 3. draw. This draw is redundant whenever pos_min == pos_max (it can only return
    # pos_min) but it still advances the stream, so it stays.
    mut_pos_nums = rng.choice(np.arange(pos_min, pos_max + 1), 1, replace=True)
    cand = mutated = None
    for mut_pos_num in mut_pos_nums:
        valid_mut_pos_num = min(int(mut_pos_num), int((p_weight > 0).sum()))
        mut_idc = rng.choice(valid_idc, valid_mut_pos_num, p=p_weight, replace=False)

        mut_token = np.repeat(cur_tokens[None], n_candidates, axis=0)
        start = 1 if keep_self else 0                    # row 0 stays the parent
        for pos in mut_idc:
            p = int(pos)
            t_weight = tw[p]
            num_valid_tok = int((t_weight > 0).sum())
            n_draw = n_candidates - start
            mut_token[start:, p] = rng.choice(
                vocab_size, n_draw, p=t_weight,
                replace=sample_replace_flag | (num_valid_tok < n_draw),
            )
            if num_valid_tok < n_draw:
                # designer.py:727 -- a second draw over the same distribution that
                # overwrites the head of the first. With replacement it changes nothing
                # distributionally; for synonymous codons num_valid_tok is at most 6, so
                # this branch fires every round and consumes a draw each time.
                valid_mut_times = min(n_draw, num_valid_tok)
                mut_token[start:start + valid_mut_times, p] = rng.choice(
                    vocab_size, valid_mut_times, p=t_weight, replace=sample_replace_flag,
                )
            # the whole column is marked tried, row 0 (the parent's own codon) included
            state[p, mut_token[:, p]] = True
        cand, mutated = mut_token, mut_idc
    return cand, mutated


def _propose_independent(rng, *, cur_tokens, tok_weights, mutable, pos_weights, state,
                         n_positions, n_candidates, allow_unchanged=True,
                         avoid_repeats=True, **_):
    """This package's own sampler: one draw per (candidate, position).

    Same allowed set and same per-draw distribution as :func:`_propose_reference`, but it
    draws each candidate's codon separately rather than a whole column at once, and it
    skips the reference's two redundant draws. Simpler to read; not stream-compatible.
    """
    length = len(cur_tokens)
    allowed = tok_weights > 0
    allowed[np.arange(length), cur_tokens] = False        # a replacement must change something
    allowed &= mutable[:, None]
    if avoid_repeats:
        free = allowed & ~state
        if not free.any():                                # tabu list exhausted -> reset
            state[:] = False
            free = allowed
        allowed = free
    open_pos = allowed.any(axis=1)
    if not open_pos.any():
        return None

    weights = np.clip(pos_weights, 0, None) * open_pos
    if weights.sum() <= 0:                                # weight is zero where we may act
        weights = open_pos.astype(float)
    weights = weights / weights.sum()

    # sampling without replacement needs k <= the number of *strictly positive* weights,
    # not just the number of open positions: the attention weight can be exactly 0 at a
    # position that is otherwise free to mutate, and once the tabu list has narrowed
    # things down there may be fewer than n_positions left with any weight at all.
    k = min(n_positions, int((weights > 0).sum()))
    positions = rng.choice(length, size=k, replace=False, p=weights)

    cand = [cur_tokens.copy()]
    if n_candidates is None:                              # exhaustive scan at one position
        pos = int(positions[0])
        mutated = positions[:1]                           # the others were never touched
        for tok in np.flatnonzero(allowed[pos]):
            row = cur_tokens.copy()
            row[pos] = tok
            cand.append(row)
    else:
        mutated = positions
        for _unused in range(max(1, n_candidates - 1)):
            row = cur_tokens.copy()
            for pos in positions:
                p = int(pos)
                choices = np.flatnonzero(allowed[p])
                if allow_unchanged and not (avoid_repeats and state[p, cur_tokens[p]]):
                    # the current codon joins its own synonym set, with the same weight as
                    # the others -- so this position may come back unchanged. It is
                    # subject to the tabu list like every other codon: the reference masks
                    # its token weights with ``~mut_states``, and its synonymous matrix
                    # lists the current codon among its own synonyms, so once a position
                    # has been drawn its own codon stops being an option there.
                    choices = np.append(choices, cur_tokens[p])
                if len(choices):
                    row[p] = int(rng.choice(choices))
            cand.append(row)
    cand = np.stack(cand)
    if avoid_repeats:
        # every codon this batch put at a drawn position is now tried -- including the one
        # the parent carries, which sits in row 0. Restricting this to the codons that
        # actually changed would leave the parent's codon untried, so the position would
        # stay open with reverting as its only available move.
        for pos in mutated:
            state[int(pos), cand[:, int(pos)]] = True
    return cand, mutated


SAMPLERS = {"reference": _propose_reference, "independent": _propose_independent}


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------
def optimize(model, alphabet, sequence, *, target="pe-cls", rounds=100,
             guide="attention", vocab="any", direction="max",
             n_positions=1, n_candidates=None, profile=None, sampler="independent",
             precision="fp32", fix_flank=2, avoid_repeats=True, allow_unchanged=True,
             seed=0, features=None,
             device=None, batch_size=16, name="seq", verbose=True, on_round=None):
    """Iteratively mutate ``sequence`` to maximize (or minimize) the head's score.

    Each round: score the current sequence and read its CTL attention weight, sample
    ``n_positions`` positions from that weight, draw ``n_candidates`` variants that
    re-randomize all of those positions at once, score them all, and keep the best. The
    parent is always among the candidates, so the score is monotone. A round therefore
    commits up to ``n_positions`` codon changes at a time, not one.

    Args:
        model, alphabet: from ``build_model("cds-fm", heads=...)``. The head must be a CTL
            head, i.e. it must emit ``<target>/attenweight``.
        sequence: the starting CDS (A/C/G/U, length a multiple of 3).
        target: the head's output key, e.g. ``"pe-cls"`` (expression) or ``"r-mrs"``.
        rounds: optimization rounds (100 for MPEPE, 50 for iCodon).
        guide: ``"attention"`` (CTL-guided), ``"uniform"`` (random baseline), or
            ``"smooth"`` (attention annealed toward uniform over the rounds).
        features: sample-level inputs the head needs, as a dict -- iCodon wants
            ``species`` / ``cell_type`` / ``datatype`` / ``utrlenlog`` / ``cdslenlog``
            and raises without them. The sample context is fixed for the whole run.
        vocab: ``"any"`` / ``"synonymous"`` / ``"profile"`` -- see ``replacement_table``.
        direction: ``"max"`` to optimize, ``"min"`` to de-optimize.
        n_positions: positions drawn per round (1 for MPEPE, 10 for iCodon). All of them
            are re-randomized together in every candidate, so one accepted round can
            change up to this many codons.
        n_candidates: how many variants to score per round, parent included (64 for
            iCodon). ``None``, the default, instead scores *every* allowed codon at the
            chosen position -- an exhaustive single-position scan, which requires
            ``n_positions=1`` and is what MPEPE used (its 72 draws over 63 options cover
            them all). Thorough at one site, but it cannot combine sites.
        allow_unchanged: when sampling a replacement for a drawn position, also allow the
            codon it already carries. On by default. Off, every drawn position really
            changes, so a round moves exactly ``n_positions`` codons. On, a candidate changes only
            a *subset* of the drawn positions, so one batch spans the 1-mutation,
            2-mutation, ... ``n_positions``-mutation neighbourhoods at once instead of only
            the widest one -- the search can still take a small good step when every big
            one is bad. This is what the reference implementation does: its synonymous
            matrix lists the current codon among the synonyms, which is why its published
            iCodon rounds move 3-8 codons rather than a flat 10, and it is worth 0.12
            ``r-mrs`` on the AausFP1 human context -- the difference between landing
            outside the published value and on it. Irrelevant to the exhaustive scan
            (``n_candidates=None``), which never reaches this branch, so MPEPE is
            unaffected either way. Note the current codon is offered only while
            ``avoid_repeats`` has not already marked it tried at that position, which is
            what the reference does -- it masks the token weights with ``~mut_states`` and
            its synonymous matrix lists the current codon among its own synonyms.
        sampler: which proposal sampler draws the candidate batch.
            ``"independent"`` (default) is this package's own -- one draw per (candidate,
            position), simpler to read. ``"reference"`` transcribes the draw sequence of
            ``engine/designer.py:mutate_inputs`` in ESM-GeneralSeq, including two
            redundant draws that affect nothing distributionally but do advance the random
            stream. The two agree on the allowed set and on every per-draw distribution,
            and differ only in the order they consume the stream -- so they explore
            different trajectories from the same seed. Use ``"reference"`` to compare
            against the published trajectories run for run; ``"independent"`` otherwise.
            The reference sampler requires an explicit ``n_candidates``.
        precision: ``"fp32"`` (default) or ``"fp16"``. Which candidate wins a round is
            often decided in the fourth decimal, so the two disagree and the runs diverge.
            The published ESM-GeneralSeq runs scored under autocast (``OPT_LEVEL: "O1"``),
            so reproducing them run for run needs ``"fp16"`` *and* the same
            ``batch_size`` -- fp16 reductions depend on the batch shape.
        profile: ``(L, V)`` array, required for ``vocab="profile"``.
        fix_flank: token slots frozen at each end (2 keeps the start and stop codons).
        avoid_repeats: don't retry a (position, codon) pair already scored; the tabu list
            resets when it would otherwise leave nothing to try. A round marks every
            codon that appeared at each drawn position across the whole candidate batch,
            the parent's own codon included -- so a position that has been visited is
            closed, with no codon left to put there. Marking only the codons that
            *changed* would leave the parent's codon untried at every visited position:
            such a position never closes and its one remaining move is a revert to where
            it started. Measured on the AausFP1 contexts, that made 20-24% of all moves
            reverts against the reference's 10-13%, reaching only 123-148 distinct
            positions against its 153-178, and cost 0.07 ``r-mrs`` on average over 24
            runs. The reference marks ``mut_states[pos, batch_tokens]`` over its full
            batch, which includes the self row it keeps at index 0.
        on_round: optional ``fn(trajectory, record)`` callback, called each round.

    Returns:
        A :class:`Trajectory`.
    """
    if sampler not in SAMPLERS:
        raise ValueError(f'sampler must be one of {sorted(SAMPLERS)}, got {sampler!r}')
    if guide not in ("attention", "uniform", "smooth"):
        raise ValueError(f'guide must be "attention", "uniform" or "smooth", got {guide!r}')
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
    propose = SAMPLERS[sampler]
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
                                    batch_size=batch_size, with_attention=True,
                                    features=features, precision=precision)
    cur_score = float(cur_score[0])
    traj = Trajectory(name, sequence, cur_score,
                      meta=dict(target=target, guide=guide, vocab=vocab, direction=direction,
                                n_positions=n_positions, rounds=rounds, seed=seed,
                                sampler=sampler, precision=precision,
                                allow_unchanged=allow_unchanged))
    if verbose:
        print(f"[{name}] start {target} = {cur_score:+.4f}   "
              f"(guide={guide}, vocab={vocab}, direction={direction})")

    for rnd in range(1, rounds + 1):
        tok_weights = replacement_table(alphabet, cur_tokens, vocab, profile).astype(float)

        if guide == "uniform":
            pos_weights = np.ones(length)
        elif guide == "attention":
            pos_weights = aw[0].astype(float)
        else:                                              # "smooth": anneal to uniform
            atten = np.clip(aw[0].astype(float), 0, None)
            atten = atten / atten.sum() if atten.sum() > 0 else np.full(length, 1.0 / length)
            # the reference anneals on the ignite epoch counter, which is 1-based
            lam = _smooth_lambda(rnd if sampler == "reference" else rnd - 1, rounds)
            pos_weights = lam * atten + (1.0 - lam) * np.full(length, 1.0 / length)

        proposal = propose(rng, cur_tokens=cur_tokens, tok_weights=tok_weights,
                           mutable=mutable, pos_weights=pos_weights, state=tried,
                           n_positions=n_positions, n_candidates=n_candidates,
                           pos_min=n_positions, pos_max=n_positions,
                           allow_unchanged=allow_unchanged, avoid_repeats=avoid_repeats,
                           keep_self=True)
        if proposal is None:
            if verbose:
                print(f"  round {rnd}: no mutable position left, stopping")
            break
        cand, positions = proposal

        scores, _ = score_sequences(model, target, cand, name=name, device=device,
                                    batch_size=batch_size, with_attention=False,
                                    features=features, precision=precision)
        best = int(pick(scores))
        improved = better(scores[best], cur_score)

        new_tokens = cand[best].copy()
        changed = np.flatnonzero(new_tokens != cur_tokens)
        codons = [(codon_of.get(int(cur_tokens[p]), "?"), codon_of.get(int(new_tokens[p]), "?"))
                  for p in changed]
        cur_tokens, cur_score = new_tokens, float(scores[best])
        if guide != "uniform":
            # re-read the attention from a forward pass over the winner *alone*, rather
            # than reusing its row from the 64-candidate batch. Under fp16 a batched
            # matmul reduces in a different order, so the same sequence does not give
            # bit-identical attention in a batch of 64 and on its own -- and the position
            # draw is a weighted sample without replacement, so a change in the last bits
            # can swap which position is picked. The reference re-reads it the same way
            # (``generate_pos_weight`` runs the model on the current single sequence at the
            # top of every round). One extra row per 64 scored.
            _, aw = score_sequences(model, target, cur_tokens[None], name=name,
                                    device=device, batch_size=batch_size,
                                    with_attention=True, features=features,
                                    precision=precision)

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
