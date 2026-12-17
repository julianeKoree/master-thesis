"""A frame model of a bridge, for one number only: the frequencies of a frame against those of a truss.

The bridges of the thesis are pin-jointed trusses. `simulations.py` compares their lowest natural
frequencies with those of the same bridge with rigid joints: 3 degrees of freedom per node,
``elasticBeamColumn`` members with a linear transformation, lumped masses without rotational
inertia. The second moment of area is that of a solid circle of the bar's cross-section,
``I = A^2 / (4 pi)``. Bearings and damping are left out: the comparison is made on pinned
supports. Nothing in ``src/vsgnn`` models bending.
"""

import numpy as np
import openseespy.opensees as ops

E_STEEL = 200e9                          # [Pa]


def inertia(area: float) -> float:
    """Second moment of area [m^4] of a solid circle of cross-section ``area`` [m^2]."""
    return area**2 / (4.0 * np.pi)


def pinned_frequencies(bridge, n_modes: int) -> np.ndarray:
    """The lowest ``n_modes`` natural frequencies [Hz] of ``bridge`` as a frame on pinned supports
    (both translations held at every support node, rotation free)."""
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)      # 2D, 3 DOF per node (ux, uy, rz)
    for idx, (x, y) in enumerate(bridge.nodes):
        ops.node(idx + 1, float(x), float(y))
    for support in bridge.supports:
        ops.fix(support.node + 1, 1, 1, 0)
    ops.geomTransf("Linear", 1)
    for tag, ((i, j), area) in enumerate(zip(bridge.members, bridge.areas), start=1):
        ops.element("elasticBeamColumn", tag, int(i) + 1, int(j) + 1, float(area), E_STEEL, inertia(float(area)), 1)
    for idx, mass in enumerate(bridge.masses):
        if mass > 0.0:
            ops.mass(idx + 1, float(mass), float(mass), 0.0)      # zero rotational inertia
    # The rotations carry no mass, so the mass matrix is singular and the default solver fails.
    eigenvalues = ops.eigen("-fullGenLapack", n_modes)
    ops.wipe()
    return np.sqrt(np.array(eigenvalues)) / (2.0 * np.pi)
