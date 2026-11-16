# engines/math_numpy.py
import numpy as np

def calculate_field(posicoes, cargas, ref_pos):
    """
    Calculates the electric field vectors using vectorized NumPy operations.
    """
    k = 8987551792.261173
    
    rvecs = ref_pos - posicoes
    rmags = np.linalg.norm(rvecs, axis=1)
    
    # Avoid division by zero
    rmags[rmags == 0] = 1e-10 
    
    rhats = rvecs / rmags[:, np.newaxis]
    
    Efs = rhats * (k * cargas[:, np.newaxis] / (rmags[:, np.newaxis]**2))
    Efs *= 1e-8 # MegaVolt per centimeter
    
    return Efs