"""Environment config for jumper.sixers_crown.

**Built by layering, not by copying.** `flat.env_cfg` is the base — six feet
grounded, the whole 20-joint action (both front arms included: they are joints
like any other), the stance and limits budget. This file adds the
celebration: turn away, both claws up, three counted pumps.

The choreography has no world and no operator:

  * commands are **neutral in training only** (the dunk's lesson, written down
    where it can be found): a policy that must turn and raise while a sampled
    twist command yanks at it has two masters; replay keeps the operator's
    path so a person can walk a crowned robot around afterwards;
  * the **spawn yaw is pinned at 0 in both modes**, because `turn_away` names
    a world direction (pi from the spawn's +x). Position stays randomised —
    where on the floor the bow happens is nobody's decision.

The weights are this task's decision:

  turn_away 2.0    — a posture task's heading is cheap to hold once turned;
  claws_raised 4.0 — the shape a video is judged on;
  crown_pumps 6.0  — the only term with a ceiling, so the loudest.
"""

from __future__ import annotations

from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp as _vel_mdp

from ..flat.env_cfg import env_cfg as _flat_env_cfg
from .mdp.terms import (
    CrownPumps, claws_raised, crown_carry, low_stance, turn_away)


def env_cfg(asset: Path | None = None, play: bool = False):
    cfg = _flat_env_cfg(asset=asset, play=play)

    # ── the celebration terms, on top of the standing budget ──
    # v3: turn_away doubled (2→4). The v2 run proved claws is *learnable* at
    # this budget (3.99/4.0 saturated by 2000 iters) but heading never moved
    # off the spawn (0.0003) — with std collapsed to 0.11 the cheapest
    # gradient won first and froze everything else; heading needed to outbid
    # comfort on its own term. Entropy raised in rl_cfg to match.
    cfg.rewards["turn_away"] = RewardTermCfg(
        func=turn_away, weight=4.0, params={"target_yaw": 3.14159265})
    # v2 (2026-11-26): claws and pumps moved from palm-z to the shoulder
    # pitch. The FK sweep showed the palm cannot clear the trunk by the old
    # 0.05 m line (global max +0.006), so v1's two loud terms could not fire
    # and the first 2000-iteration run learned nothing about them. The lines
    # below are signal units, measured from `assets/jumper/jumper_sixers.xml`
    # (raised pose: J1 = -3.2 on both sides, palm +0.006 / ~17 cm above home).
    # Lines on the reachable scale: stow 0, full raise 1.6 (J1 ~ -2.67 —
    # the FK max 2.13 is the asymptote, but the arm's PD settles toward it
    # over 3-4 s, so the lines sit where a 60-step pump stroke provably
    # crosses; measured live 2026-11-26: action -1 hits sig 1.89 at 150
    # steps, 2.20 at 200). Pump press to sig 0.9 = J1 -1.97 — a visible
    # half-swing down, and hello's own wave amplitude (1.6 rad) lives
    # comfortably inside this hysteresis band.
    cfg.rewards["claws_raised"] = RewardTermCfg(
        func=claws_raised, weight=4.0, params={"lo": 1.10, "hi": 1.60})
    # v5: crown_pumps is now the DENSE cycle term (the detector it always
    # claimed to be was broken — see the class docstring: `was_up` was
    # overwritten every step so the crossing could never fire, four runs of
    # "pumps 0.0000" were this bug, not economics). It pays phase velocity
    # (press-down while latched up, raise-back after the `lo` crossing,
    # clamped at v_full=0.02 signal/step ~ the PD's committed rate) plus the
    # 1.0 crossing event, and goes silent after `target` cycles where
    # `crown_carry` takes the hold over. Weight 8: the term now carries the
    # choreography's bulk income, not just its checkpoints.
    cfg.rewards["crown_pumps"] = RewardTermCfg(
        func=CrownPumps, weight=8.0,
        params={"hi": 1.60, "lo": 0.90, "target": 3, "v_full": 0.02,
                "stance_floor": 0.062, "stance_width": 0.012})
    # v3 (the pump-economics fix, see `crown_carry`'s docstring): claws
    # held-static paid ~4/step forever and a pump costs ~50 steps of it —
    # v2's 3.99/0.00/0.00 line (claws saturated, pumps AND turn never fired)
    # is that arithmetic playing out exactly as written. `crown_carry` pays
    # the raised cone ONLY after three counted pumps: the full
    # choreography becomes the richest standing posture, and the static hold
    # it displaces (4.0) only the starting basin it was. v6 raised the cone
    # 8.0 -> 12.0: with the pump income now gated to standing, the post-3
    # hold must clearly out-earn re-raise churn at the same stance, which is
    # the collapse v5b's tail showed (carry 5.2 -> 0.01 while pumps held 6.7).
    cfg.rewards["crown_carry"] = RewardTermCfg(
        func=crown_carry, weight=12.0, params={"hi": 1.60, "lo": 1.10,
                                               "required": 3})

    # ── v6 (2026-12-14): THE STANCE FLOOR ──────────────────────────────
    # v5b learned turn, raise and pump — then lay down to do it. Measured on
    # model_5997 (`probe_stance.py`): PD idle stance 0.099 m, policy 0.058 m,
    # deterministic and sampled alike, action rms 5.9 (arms pinned against
    # limits). The reward table had NO height constraint anywhere: crown
    # builds on `flat`, and `low_stance`/`too_low` live in `five_foot`, which
    # only the dunk inherits. 8/step of pump income was torso-blind, and
    # flopping was the honest optimum. The celebration terms are now
    # multiplied by `stance_gate` (zero income below 0.080 m — see the term
    # docstrings); what the gate cannot do is *point out of* a flop (every
    # flopped state reads identically zero), so two more pieces:
    #
    #   low_stance -6.0 — the smooth slope: at the measured flop it charges
    #     ~0.3/step, exactly 0 at stance. Anchored NOT at the PD idle settle
    #     but at the height the celebration itself lives at — measured profile
    #     (`verify_gate.py`, raised-claw pose 0.083, arm-press pose 0.097-1.03,
    #     no-action idle 0.099): a target of 0.099 would tax the raised pose
    #     itself, the classic comfort-term-opposes-the-task trap. 0.079 puts
    #     the whole working band above zero and the flop (0.058) at 0.07.
    #   too_low 0.050 — a belly-lying episode is 20 s of nothing; end it.
    #     Below the flop plateau (0.055-0.065) so a collapsing policy is not
    #     insta-terminated, above true collapse; the gate floor 0.062 is where
    #     its income already died, so this only prunes the hopeless tail.
    cfg.rewards["low_stance"] = RewardTermCfg(
        func=low_stance, weight=-6.0,
        params={"target_height": 0.079})
    cfg.terminations["too_low"] = TerminationTermCfg(
        func=_vel_mdp.root_height_below_minimum,
        params={"minimum_height": 0.050})

    # ── v4: zero the standing-comfort trackers (the dunk v5 lesson) ────────
    # The flat base pays track_linear 2.0 + track_angular 2.0 for following
    # the (pinned-zero) twist command — a ~4/step standing bonus that fights
    # the celebration head-on: turning away IS deviating from the zero yaw
    # command, and a press-down perturbs the stance. v3 measured the result:
    # turn_away crawled 0.0003 -> 0.006 despite the weight raise, because it
    # had to outbid the tracker pair's *sum* from the wrong side. dunk hit
    # the identical wall at v4 and zeroed these terms at v5 ("they no longer
    # describe the task's goal, they oppose it"); crown is doing it now.
    # The safety floor stays: upright/pose/dof limits/self-collision, and
    # fell_over termination.
    for comfort in ("track_linear_velocity", "track_angular_velocity"):
        if comfort in cfg.rewards:
            cfg.rewards[comfort].weight = 0.0

    # ── v2b: THE ARM JOINS THE ACTION PROPERLY ────────────────────────────
    # The FK fix alone was not enough: every actuator here runs the family's
    # position scale 0.25, so a policy action of ±1 moves J1 only ±0.25 rad
    # around its -1.066 default — the raised signature (J1 ~ -2.8, palm above
    # trunk) sat 1.7 rad OUTSIDE the commanded range. No reward could have
    # bought what the action space could not reach; this is the deeper root
    # of v1's silence, and the reason a term-only v2 would have failed too.
    # The dunk's v7 finger is the precedent (scale 0.75 = the travel the task
    # needs, stated where it can be found). 2.2 spans the FK maximum exactly:
    # target = -1.066 + 2.2*(-1) = -3.266, one hair past the palm-z optimum
    # (-3.2) — measured, then set, not guessed.
    action = cfg.actions["joint_pos"]
    for joint in ("LF_J1_joint", "RF_J1_joint"):
        action.scale = {**action.scale, joint: 2.2}

    # ── spawn: yaw pinned (the heading target is a world direction) ──
    reset = cfg.events.get("reset_base")
    if reset is None:
        raise ValueError("crown pins the spawn yaw, and this config has no 'reset_base'")
    pose = dict(reset.params.get("pose_range", {}))
    pose["yaw"] = (0.0, 0.0)
    reset.params["pose_range"] = pose

    # ── neutral commands, training only ──
    if not play:
        stilled = []
        for name, command in cfg.commands.items():
            for field_name in ("rel_standing_envs", "rel_neutral_envs"):
                if hasattr(command, field_name):
                    setattr(command, field_name, 1.0)
                    stilled.append(f"{name}.{field_name}")
        if not stilled:
            raise ValueError("crown wants neutral commands; no command term carries them")
    return cfg
