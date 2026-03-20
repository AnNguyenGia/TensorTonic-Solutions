import numpy as np
def elu(x, alpha):
    """
    Apply ELU activation to each element.
    """
    # Write code here
    res = []
    for _ in x:
        if _ > 0:
            res.append(_)
        else:
            res.append(alpha*(np.exp(_)-1))

    return res