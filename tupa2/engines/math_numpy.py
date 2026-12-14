#Marcelo D. Polêto - mdpoleto[at]ufv.br
#Dec 2026

import numpy as np

from tupa2.lib.constants import K_COULOMB, V_PER_M_TO_MV_PER_CM

def compute_field(positions, charges, ref_pos):
    """
    Calculates the electric field vectors using vectorized NumPy operations.
    """
    
    rvecs = ref_pos - positions
    rmags = np.linalg.norm(rvecs, axis=1)
    
    # Avoid division by zero
    rmags[rmags == 0] = 1e-10 
    
    rhats = rvecs / rmags[:, np.newaxis]
    
    Efs = rhats * (K_COULOMB * charges[:, np.newaxis] / (rmags[:, np.newaxis]**2))
    Efs *= V_PER_M_TO_MV_PER_CM # convert to MegaVolt per centimeter
    
    return Efs



def compute_field_on_grid(
    xs_m, ys_m, zs_slab_m, atom_positions_m, atom_charges_C,
    batch_size=256,
):
    """Compute the total electric field at every grid point in a Z-slab.

    Atoms are processed in batches of ``batch_size`` to bound the size
    of the 4D intermediate arrays to ``(Mx, My, chunk, batch_size)``.
    """

    Mx = xs_m.shape[0]
    My = ys_m.shape[0]
    chunk = zs_slab_m.shape[0]

    # Reshape grid axes for broadcast against atoms
    X = xs_m.reshape(Mx, 1, 1, 1)
    Y = ys_m.reshape(1, My, 1, 1)
    Z = zs_slab_m.reshape(1, 1, chunk, 1)

    E_x = np.zeros((Mx, My, chunk), dtype=np.float64)
    E_y = np.zeros((Mx, My, chunk), dtype=np.float64)
    E_z = np.zeros((Mx, My, chunk), dtype=np.float64)

    n_atoms = atom_positions_m.shape[0]
    for start in range(0, n_atoms, batch_size):
        end = min(start + batch_size, n_atoms)
        bx = atom_positions_m[start:end, 0].reshape(1, 1, 1, -1)
        by = atom_positions_m[start:end, 1].reshape(1, 1, 1, -1)
        bz = atom_positions_m[start:end, 2].reshape(1, 1, 1, -1)
        bq = atom_charges_C[start:end].reshape(1, 1, 1, -1)

        rx = X - bx                               # (Mx, My, chunk, B)
        ry = Y - by
        rz = Z - bz
        r_mag = np.sqrt(rx * rx + ry * ry + rz * rz)
        r_mag = np.where(r_mag == 0.0, 1e-10, r_mag)
        fac = K_COULOMB * bq / (r_mag * r_mag * r_mag)

        E_x += (rx * fac).sum(axis=-1)
        E_y += (ry * fac).sum(axis=-1)
        E_z += (rz * fac).sum(axis=-1)

    E_x *= V_PER_M_TO_MV_PER_CM
    E_y *= V_PER_M_TO_MV_PER_CM
    E_z *= V_PER_M_TO_MV_PER_CM

    return np.stack([E_x, E_y, E_z], axis=0)