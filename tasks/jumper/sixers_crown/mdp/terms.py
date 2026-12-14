"""Crown terms: heading away, claws above the head, three counted pumps.

Nothing here adds observations — the policy's state already carries every
joint, and the palm heights below are derived, not sensed. That keeps the
export path clean (sixers_dunk learned that lesson the hard way, in the
other direction).

Heads are geometric: a palm is *raised* when its world z clears the trunk's
by `margin`; a pump is a fall below the lowered line followed by a rise back
over the raised line, counted per environment. The counter lives in the term
instance (a class term: mjlab instantiates `func(cfg=…, env=…)` once and
calls it as `func(env, **params)` every step), and `reset` zeroes it on
episode end, so every attempt is three fresh pumps.
"""

from __future__ import annotations

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.manager_base import ManagerTermBase

PALM_BODIES = ("LF_palm_link", "RF_palm_link")
TRUNK = "base_link"


def _body_ids(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Indices of [LF_palm, RF_palm, trunk] on the body-pose axis, cached.

    `Entity.find_bodies` is the entity's own name→index resolution and
    `preserve_order=True` pins the column order to the lookup list, so what
    reads below is always (left palm, right palm, trunk).
    """
    ids = getattr(env, "_crown_body_ids", None)
    if ids is None:
        robot = env.scene["robot"]
        found, names = robot.find_bodies([*PALM_BODIES, TRUNK], preserve_order=True)
        assert names == [*PALM_BODIES, TRUNK], f"crown body lookup drifted: {names}"
        ids = torch.tensor(found, device=robot.data.device, dtype=torch.long)
        env._crown_body_ids = ids
    return ids


def _palm_lift(env: ManagerBasedRlEnv) -> torch.Tensor:
    """min(z_LF_palm, z_RF_palm) - z_trunk: how far the *lower* claw sits
    above the body. min is the point: one claw up is not a crown.

    v2 NOTE: kept for the module history and the video-check scripts, but the
    crown rewards no longer read it — the FK scan (2026-11-26, model sweep
    over the full J1 range at the deployment HOME pose) showed the palm tops
    out **6 mm above the trunk**: `margin` 0.05 was geometrically impossible,
    which is why 2000 iterations produced zero claws and zero pumps. The
    reachable signature is the shoulder-pitch joint itself; see `_j1_lift`.
    """
    pose = env.scene["robot"].data.body_link_pose_w[:, _body_ids(env)]
    return torch.minimum(pose[:, 0, 2], pose[:, 1, 2]) - pose[:, 2, 2]


#: v2 (FK-measured): the raised-claw shoulder-pitch target, per side. Both
#: J1 axes are (0,1,0) with the same range, and the palm-z sweep is the same
#: curve mirrored in sign per side, so ONE value raises both arms: J1 ~ -3.2
#: sits the palms at their global max (+0.006 above trunk, ~17 cm above home;
#: `assets/jumper/jumper_sixers.xml`, 0.4 deg sweep grid). The stow value is
#: ~-1.8, so the action target `(-3.2 - default)/scale` ≈ -0.7 lies well
#: inside [-1, 1] at the family's ~0.27 actuator scale — two orders of
#: magnitude more reachable than the z-line it replaces.
J1_RAISE = -3.20
J1_RAISE_LO = -3.05      # pump hysteresis: press below this counts as a down-stroke
# The sim's stow (measured 2026-11-26: both J1 default to -1.066 in
# `jumper_sixers.xml`; the hardware deployment HOME sits deeper at -1.84,
# which is hello's *raised* row in this action space, not its rest). The
# signal therefore starts at 0 at the sim stow and reaches 1.73 at the FK
# maximum — env_cfg's lines (1.3/1.7) sit on this scale, and the action
# scale raised to 1.5 is what makes the upper end COMMANDABLE at all
# (0.25 could only reach -1.316; see the v2b note in env_cfg).
J1_HOME_APPROX = -1.066


def _j1_positions(env: ManagerBasedRlEnv) -> torch.Tensor:
    """[B, 2] the two shoulder-pitch joint positions (LF_J1, RF_J1), cached
    column indices like `_body_ids` above."""
    ids = getattr(env, "_crown_j1_ids", None)
    robot = env.scene["robot"]
    if ids is None:
        found, names = robot.find_joints(["LF_J1_joint", "RF_J1_joint"],
                                         preserve_order=True)
        assert names == ["LF_J1_joint", "RF_J1_joint"], f"crown joint lookup drifted: {names}"
        ids = torch.tensor(found, device=robot.data.device, dtype=torch.long)
        env._crown_j1_ids = ids
    return robot.data.joint_pos[:, ids]


def _arm_signal(env: ManagerBasedRlEnv) -> torch.Tensor:
    """The crown's ONE observable, in joint space: mean shoulder-pitch
    advance past a mid-stow line, `(-J1 + J1_HOME_APPROX)` centred so the
    stow sits at ~0 and the raised pose at ~1.4.

    Mean (not min, as `_palm_lift` used): each claw pumps with its own joint,
    a half-raised pair is still visibly a celebration, and the mirrored
    symmetry augmentation (on for this task) reflects LF<->RF without
    touching a mean. The sign flip is because raising = J1 *decreasing*.
    """
    j1 = _j1_positions(env)
    return (-j1 + J1_HOME_APPROX).mean(dim=1)


def _yaw_rad(env: ManagerBasedRlEnv) -> torch.Tensor:
    q = env.scene["robot"].data.root_link_quat_w      # (w, x, y, z)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _trunk_z(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Trunk height above the environment's own floor (metres)."""
    robot = env.scene["robot"]
    return robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def stance_gate(env: ManagerBasedRlEnv, floor: float = 0.062,
                width: float = 0.012) -> torch.Tensor:
    """v6 (THE FLOP FIX): 1 standing tall, 0 flopped, smooth between.

    The v5b run trained the choreography and then lay down to do it: measured
    on `model_5997` (`probe_stance.py`, 2026-12-14), the PD's own idle stance
    settles at **0.099 m** and the policy holds **0.058 m** — deterministic
    and sampled actions alike, so it was neither a render artefact nor play
    contamination. Root cause is arithmetic, not behavioural: crown layers on
    `flat`, whose reward table carries **no height term at all** (`too_low`,
    `low_stance`, `body_height_hold` live in `five_foot`, and only the dunk
    inherits them), so 8/step of pump income is torso-blind and flopping is
    the cheapest way to swing the arms. The dunk needed the opposite licence
    (v12.5: the crouch IS the push pose) — a celebration has no such excuse,
    standing is what celebrating looks like.

    The lines are measured, not guessed (`verify_gate.py` 2026-12-14 height
    profile): no-action idle 0.099, arm-press 0.097-1.03, **raised-claw pose
    0.083**, v5b flop 0.058. `floor` 0.062 (full gate open by 0.074) leaves
    the raised pose fully paid with 14 mm of margin above the flop — the
    first cut at 0.080 gated *the celebration itself* out of existence
    (raised pose measured 0.079-0.083), which is how this term was nearly
    wrong in the other direction. `width` 0.012 gives the climb a gradient:
    at a hard cliff every flopped state reads identically zero and the
    policy cannot see *up*. Every celebration income multiplies by this.
    """
    return ((_trunk_z(env) - floor) / width).clamp(0.0, 1.0)


def low_stance(env: ManagerBasedRlEnv, target_height: float = 0.079) -> torch.Tensor:
    """Squared fraction of the stance the trunk sits below (0 at/above).

    five_foot's term, re-implemented here rather than imported: crown builds
    on `flat` and the five_foot package drags a world the task must not have.
    Same normalisation rationale (weight reads as stance fractions, not m^2).
    Complements the gate: the gate is the cliff at 0.062, this is the smooth
    slope that points out of it — at the measured 0.058 flop it charges
    0.07/unit-weight per step, at the working stance (0.079+) exactly zero.
    """
    return (((target_height - _trunk_z(env)).clamp(min=0.0)
             / target_height).square())


def turn_away(env: ManagerBasedRlEnv, target_yaw: float = 3.14159265) -> torch.Tensor:
    """1 facing `target_yaw`; the spawn yaw is pinned at 0, so away = pi."""
    err = torch.remainder(_yaw_rad(env) - target_yaw + torch.pi, 2.0 * torch.pi) - torch.pi
    return 0.5 * (1.0 + torch.cos(err))


def claws_raised(env: ManagerBasedRlEnv, lo: float = 1.10, hi: float = 1.60,
                 cap_steps: int = 250) -> torch.Tensor:
    """v4: the raised-claws ramp, but it pays only for the first
    `cap_steps` of each episode (5 s of the 20 s).

    v3's cap failure mode explained: with claws paying 4/step *forever*, a
    press-down costs ~600 episode-total reward to earn a 6-point pump event —
    the policy correctly refuses the excursion, and pumps stay at 0 (v3 run:
    claws 3.989 saturated, pumps 0.0000 through 4000 iterations). Capping
    the raise income makes the choreography phase-local and monotone:
    raise first (early income), then holding high pays nothing, the dip
    costs nothing, pump events (+6 each) are PURE gain, and three of them
    unlock `crown_carry` at 8/step for the rest of the episode. The gradient
    chain raise -> dip -> pump -> carry now points forward at every step.
    `env.episode_length_buf` counts policy steps since the env's last reset
    (`manager_based_rl_env.py:453`), so the cap is per-episode, not global.

    v6: multiplied by `stance_gate` — a flopped crab does not get paid for
    waving its claws (measured 0.058 m against a 0.079 m working stance; see
    `stance_gate`).
    """
    ramp = ((_arm_signal(env) - lo) / (hi - lo)).clamp(0.0, 1.0)
    gate = (env.episode_length_buf <= cap_steps).float()
    return ramp * gate * stance_gate(env)


class CrownPumps(ManagerTermBase):
    """The pump cycle: dense phase velocity, plus the counted crossing.

    v5 (2026-12-01, THE BUG): v1-v4 all counted pumps exactly zero, and four
    training runs blamed economics, exploration, or comfort terms. All wrong:
    the event itself was **physically unfireable**. v4's detector required
    `was_up & lift < lo` while overwriting `was_up = lift > hi` *every step*:
    a lowering arm leaves `hi` dozens of steps before it reaches `lo` (the PD
    traverses the 0.7 gap at ~0.013/step), so `was_up` was always False by the
    time the crossing happened. No policy, however willing, could ever score
    a pump. The hysteresis now LATCHES: `was_up` survives the middle band and
    clears only at the `lo` crossing itself — the textbook Schmitt trigger the
    v2 docstring always claimed this was.

    v5b (the dense ladder, the dunk `ball_progress` lesson): the fix above
    makes a pump possible; this makes it *discoverable*. A press-down is
    ~140 steps of movement that previously paid nothing until its final
    instant — a gradient-free tunnel at std 0.25. Now every step of a live
    cycle pays its phase velocity: downward speed while `was_up`, upward
    speed after the crossing until re-raised, both clamped by `v_full`
    (measured PD rate 0.013/step -> a committed press scores ~0.6). The
    cycle's crossing fires the old 1.0 event bonus on top, and the whole
    term goes silent after `target` pumps — the carry cone is what pays the
    holding pose from there, so the ritual (raise, 3 pumps, hold the crown)
    is the only monotone optimum.

    The counter is published to `env._crown_pump_count` for `crown_carry`.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        params = getattr(cfg, "params", {}) or {}
        self.hi = float(params.get("hi", 1.60))
        self.lo = float(params.get("lo", 0.90))
        self.target = int(params.get("target", 3))
        self.v_full = float(params.get("v_full", 0.02))
        self.stance_floor = float(params.get("stance_floor", 0.080))
        self.stance_width = float(params.get("stance_width", 0.012))
        n, dev = env.num_envs, env.device
        # v5b: the reward manager calls `func.reset(env_ids=...)` with NO env
        # argument (`reward_manager.py:113`), so the signal re-read below
        # needs the env kept by reference. v5's reset referenced a bare
        # `env` name -> NameError on the first episode end; the 5-iteration
        # Colab smoke ran long enough to terminate episodes and died there,
        # while a 2-iteration local run never called reset and looked clean.
        self._env = env
        self._count = torch.zeros(n, device=dev, dtype=torch.long)
        self._was_up = torch.zeros(n, device=dev, dtype=torch.bool)
        self._prev: torch.Tensor | None = None

    def reset(self, env_ids):
        if isinstance(env_ids, slice) or env_ids is None:
            env_ids = torch.arange(self._count.shape[0], device=self._count.device)[
                env_ids if env_ids is not None else slice(None)]
        self._count[env_ids] = 0
        self._was_up[env_ids] = False
        if self._prev is not None:           # no fake velocity across resets
            self._prev[env_ids] = _arm_signal(self._env)[env_ids]

    def __call__(self, env: ManagerBasedRlEnv, **_params) -> torch.Tensor:
        lift = _arm_signal(env)
        v = lift if self._prev is None else lift - self._prev
        self._prev = lift.clone()
        standing = stance_gate(env, self.stance_floor, self.stance_width)
        up = self._was_up                       # this step's phase label
        crossed = lift < self.lo
        # v6: a press-down only COUNTS as a pump while standing. The state
        # machine still advances (prev/latch must keep tracking the arm or a
        # stand-back-up would credit a press that never happened upright), but
        # the flopped version of the ritual is incomeless AND uncounted.
        fell = up & crossed & (standing > 0.5)
        # LATCHING hysteresis (v5): up stays set through the middle band and
        # clears only at `lo`; sets at `hi`. v4 cleared in the band — dead.
        self._was_up = (lift > self.hi) | (up & ~crossed)
        self._count += fell.long()
        self._count.clamp_(max=self.target)   # the choreography ends at three;
        # carry's >= gate stays honest either way, but the published tally
        # should read like counted pumps, not like an unbounded oscillator.
        live = (self._count < self.target).float()
        # Phase-directed payment: `up` state buys downward velocity, `down`
        # state buys upward. There is no farmable fixed point: mid-band
        # jitter while `down` pays only its upward half, which drags the
        # signal to `hi` and hands the cycle to the press phase — a policy
        # that starts wobbling ends up pumping. No `count > 0` precondition:
        # the first press-down must be paid too, it is the behaviour we are
        # teaching (the raise that precedes it is `claws_raised`'s job).
        dense = torch.where(up, (-v).clamp(0.0, self.v_full),
                            v.clamp(0.0, self.v_full)) / self.v_full
        env._crown_pump_count = self._count
        return (dense + fell.float()) * live * standing


def crown_carry(env: ManagerBasedRlEnv, hi: float = 1.60, lo: float = 1.10,
                required: int = 3) -> torch.Tensor:
    """v3 (the pump economics fix): the raised-claws cone, but it pays **only
    after the counted pumps are complete**.

    Why this exists: v2 measured that a fully raised claw held forever pays
    `claws_raised` every step of a 20 s episode (~4000 total), while one pump
    costs ~50 steps of halved income to earn a weight-6 event — *holding
    still is the rational optimum and pumping is arithmetic nonsense*. The
    run confirmed it: claws saturated at 3.99/4.0, pumps exactly 0. This
    term inverts the payoff — the cheap chair of static holding pays only
    the modest `claws_raised` during the press cycles; the FULL crown income
    unlocks behind the three pumps, so the choreography becomes strictly
    richer than either of its shortcuts. `required` matches `CrownPumps`
    `target`, and the cone lines match that term's `hi`/`lo` pair: one
    raised line, three consumers, all stated.

    The counter is published by `CrownPumps.__call__` (`env._crown_pump_count`);
    before this term has ever run (a fresh env, first calls) it is zero, which
    is the correct "no crown yet" reading.
    """
    count = getattr(env, '_crown_pump_count', None)
    done = (count >= required).float() if count is not None else torch.zeros(
        env.num_envs, device=env.device)
    cone = ((_arm_signal(env) - lo) / (hi - lo)).clamp(0.0, 1.0)
    return cone * done * stance_gate(env)
