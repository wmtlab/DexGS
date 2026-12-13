"""Static configuration for the ShadowHand: names, drive gains, contacts.

Everything that used to live in ``components_name.py``, ``gym_config.py``,
``urdf_config.py`` and ``disable_collision_groups.py`` is collected here because
all of it is hand-tuned for this one robot and none of it is reused elsewhere.

Sections
--------
1. Joint and link names.
2. Per-joint drive parameters (``robot_dof_params``).
3. Contact materials and patch radii (``hand_config``).
4. Self-collision pairs that are switched off (``hand_groups``).
"""

from typing import Dict, List

hand_joints_name = [
    'rh_WRJ2', 'rh_WRJ1',
    'rh_FFJ4', 'rh_MFJ4', 'rh_RFJ4', 'rh_LFJ5', 'rh_THJ5',
    'rh_FFJ3', 'rh_MFJ3', 'rh_RFJ3', 'rh_LFJ4', 'rh_THJ4',
    'rh_FFJ2', 'rh_MFJ2', 'rh_RFJ2', 'rh_LFJ3', 'rh_THJ3',
    'rh_FFJ1', 'rh_MFJ1', 'rh_RFJ1', 'rh_LFJ2', 'rh_THJ2',
    'rh_LFJ1', 'rh_THJ1',
]
"""Names of the 24 actuated joints, in the order used by ``robot_dof_params``."""

useful_hand_link_names = dict(
    pre_palm=[
        'rh_forearm', 'rh_wrist'
    ],
    palm=['rh_palm'],
    th=[
        'rh_thbase', 'rh_thproximal', 'rh_thhub', 'rh_thmiddle', 'rh_thdistal',
    ],
    ff=[
        'rh_ffknuckle', 'rh_ffproximal', 'rh_ffmiddle', 'rh_ffdistal',
    ],
    mf=[
        'rh_mfknuckle', 'rh_mfproximal', 'rh_mfmiddle', 'rh_mfdistal',
    ],
    rf=[
        'rh_rfknuckle', 'rh_rfproximal', 'rh_rfmiddle', 'rh_rfdistal',
    ],
    lf=[
        'rh_lfmetacarpal', 'rh_lfknuckle', 'rh_lfproximal', 'rh_lfmiddle', 'rh_lfdistal',
    ],
    tip=[
        'rh_thtip', 'rh_fftip', 'rh_mftip', 'rh_rftip', 'rh_lftip',
    ],  # tip 同样没有体积
    no_vol=["world", "rh_manipulator", "rh_imu"] + ["rh_thtip", "rh_fftip", "rh_mftip", "rh_rftip", "rh_lftip"] + ["rh_thbase", "rh_thhub"],
)
"""Links grouped by finger.

``no_vol`` lists links that carry no collision volume (virtual frames, tips and a
few helper links) and must be excluded from contact-force bookkeeping.
"""

distal_link_names = [
    'rh_thdistal', 'rh_ffdistal', 'rh_mfdistal', 'rh_rfdistal', 'rh_lfdistal',
]
middle_link_names = [
    'rh_thmiddle', 'rh_ffmiddle', 'rh_mfmiddle', 'rh_rfmiddle', 'rh_lfmiddle',
]
proximal_link_names = [
    'rh_thproximal', 'rh_ffproximal', 'rh_mfproximal', 'rh_rfproximal', 'rh_lfproximal',
]

robot_dof_params = {
    "rh_WRJ2": {"stiffness": 5.0, "damping": 0.5, "effort": 4.785, "friction": 0.0, "velocity": 100.0, "armature": 0.005},
    "rh_WRJ1": {"stiffness": 5.0, "damping": 0.5, "effort": 2.175, "friction": 0.0, "velocity": 100.0, "armature": 0.005},
    "rh_FFJ4": {"stiffness": 1.0, "damping": 0.1, "effort": 0.9, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_FFJ3": {"stiffness": 1.0, "damping": 0.1, "effort": 0.9, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_FFJ2": {"stiffness": 1.0, "damping": 0.1, "effort": 0.7245, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_FFJ1": {"stiffness": 0.0, "damping": 0.1, "effort": 3.4028235e38, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_MFJ4": {"stiffness": 1.0, "damping": 0.1, "effort": 0.9, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_MFJ3": {"stiffness": 1.0, "damping": 0.1, "effort": 0.9, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_MFJ2": {"stiffness": 1.0, "damping": 0.1, "effort": 0.7245, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_MFJ1": {"stiffness": 0.0, "damping": 0.1, "effort": 3.4028235e38, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_RFJ4": {"stiffness": 1.0, "damping": 0.1, "effort": 0.9, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_RFJ3": {"stiffness": 1.0, "damping": 0.1, "effort": 0.9, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_RFJ2": {"stiffness": 1.0, "damping": 0.1, "effort": 0.7245, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_RFJ1": {"stiffness": 0.0, "damping": 0.1, "effort": 3.4028235e38, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_LFJ5": {"stiffness": 1.0, "damping": 0.1, "effort": 0.9, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_LFJ4": {"stiffness": 1.0, "damping": 0.1, "effort": 0.9, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_LFJ3": {"stiffness": 1.0, "damping": 0.1, "effort": 0.9, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_LFJ2": {"stiffness": 1.0, "damping": 0.1, "effort": 0.7245, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_LFJ1": {"stiffness": 0.0, "damping": 0.1, "effort": 3.4028235e38, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_THJ5": {"stiffness": 1.0, "damping": 0.1, "effort": 2.3722, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_THJ4": {"stiffness": 1.0, "damping": 0.1, "effort": 1.45, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_THJ3": {"stiffness": 1.0, "damping": 0.1, "effort": 0.99, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_THJ2": {"stiffness": 1.0, "damping": 0.1, "effort": 0.99, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
    "rh_THJ1": {"stiffness": 1.0, "damping": 0.1, "effort": 0.81, "friction": 0.0, "velocity": 100.0, "armature": 0.001},
}
"""Per-joint drive parameters.

``stiffness`` / ``damping`` are the PD gains, ``effort`` the torque limit,
``friction`` the joint friction, ``velocity`` the per-joint max velocity and
``armature`` the rotor inertia written into the physics articulation.
"""

th_link_names = useful_hand_link_names["th"]
middle_link_names_not_th = list(set(middle_link_names) - set(th_link_names))
proximal_link_names_not_th = list(set(proximal_link_names) - set(th_link_names))
th_link_names_not_distal = list(set(th_link_names) - {"rh_thdistal"})

hand_config = dict(
    _materials=dict(
        tip=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0),
        middle_proximal=dict(static_friction=1.5, dynamic_friction=1.5, restitution=0.0),
        palm=dict(static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
    ),
    link={
        **{link: dict(material="tip", patch_radius=0.012, min_patch_radius=0.01) for link in distal_link_names},
        **{link: dict(material="middle_proximal", patch_radius=0.004, min_patch_radius=0.0025) for link in middle_link_names_not_th + proximal_link_names_not_th},
        **{link: dict(material="middle_proximal", patch_radius=0.007, min_patch_radius=0.005) for link in th_link_names_not_distal},
        **{"rh_lfmetacarpal": dict(material="palm", patch_radius=0.008, min_patch_radius=0.005)},
        **{"rh_palm": dict(material="palm", patch_radius=0.015, min_patch_radius=0.01)},
    },
)
"""Contact materials and patch radii, passed to the URDF loader as ``urdf_config``.

Patch radii are roughly half of the smallest contact surface on each link; the
soft finger pads get higher friction than the palm so that a grasp can slide on
the palm while still holding the fingertips.
"""

hand_root_groups = useful_hand_link_names["palm"] + useful_hand_link_names["pre_palm"]

th_groups_no_distal = list(set(useful_hand_link_names["th"]) - {"rh_thdistal"})  # keep thumb fingertip self-collision active

def _mpk_groups(finger: str) -> List[str]:
    return [f"rh_{finger}middle", f"rh_{finger}proximal", f"rh_{finger}knuckle"]

def _dmp_groups(finger: str) -> List[str]:
    return [f"rh_{finger}distal", f"rh_{finger}middle", f"rh_{finger}proximal"]

hand_groups: Dict[str, List[str]] = dict(
    ffmpk_rf=_mpk_groups("ff") + useful_hand_link_names["rf"] + hand_root_groups,
    ffmpk_lf=_mpk_groups("ff") + useful_hand_link_names["lf"] + hand_root_groups,
    mfmpk_lf=_mpk_groups("mf") + useful_hand_link_names["lf"],
    rfmpk_ff=_mpk_groups("rf") + ["rh_ffdistal"] + hand_root_groups,
    rfmpk_th=_mpk_groups("rf") + th_groups_no_distal,
    lfmpkme_ff=_mpk_groups("lf") + ["rh_lfmetacarpal"] + ["rh_ffdistal"],
    lfmpkme_mf_th=_mpk_groups("lf") + ["rh_lfmetacarpal"] + _mpk_groups("mf")[1:] + th_groups_no_distal + hand_root_groups,
    mfd_lfkme=["rh_mfdistal"] + ["rh_lfknuckle", "rh_lfmetacarpal"],
    mfdm_root=["rh_mfdistal", "rh_mfmiddle"] + hand_root_groups,
    thd_preplam=["rh_thdistal"] + useful_hand_link_names["pre_palm"],
    # knuckle(thbase) groups
    lfkme_rf=["rh_lfknuckle", "rh_lfmetacarpal"] + useful_hand_link_names["rf"],
    rfk_mf=["rh_rfknuckle"] + useful_hand_link_names["mf"],
    rfk_lf=["rh_rfknuckle"] + _dmp_groups("lf"),
    mfk_ff=["rh_mfknuckle"] + useful_hand_link_names["ff"],
    mfk_rf=["rh_mfknuckle"] + _dmp_groups("rf"),
    ffk_th=["rh_ffknuckle"] + useful_hand_link_names["th"],
    ffk_mf=["rh_ffknuckle"] + _dmp_groups("mf"),
    thbase_ff=["rh_thbase"] + _dmp_groups("ff"),
    thbase_mf=["rh_thbase"] + _dmp_groups("mf"),
    thbase_rf=["rh_thbase"] + _dmp_groups("rf"),
    thbase_lf=["rh_thbase"] + _dmp_groups("lf"),
    thdistal_mfk_rfk_lfk=["rh_thdistal", "rh_mfknuckle", "rh_rfknuckle", "rh_lfknuckle"],
)
"""Self-collision pairs that are switched off.

Each entry is a list of links whose mutual collisions are disabled.
``shadowhand.py`` turns every group into one collision-group bit, so the number of
groups is bounded by the 32 available bits.
"""
