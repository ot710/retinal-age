'''
Compare effect sizes in males and females with a z test.

Bash command:
nice nohup python3.8 -u compare_sexes_effects.py >> ./out/compare_sexes_effects.out &
'''

import pandas as pd
import numpy as np
from scipy.stats import norm

def z_test(b1, b2, se1, se2, tail='two'):
    # z test for difference in means
    z = (b1 - b2) / np.sqrt(se1**2 + se2**2)
    if tail == 'two':
        # two-tailed p-value
        p = 2 * norm.sf(np.abs(z))
    else:
        # one-tailed p-value
        p = norm.sf(z)
    return z, p

if __name__ == '__main__':
    # Compare RAD heritabilities
    h2_f = 0.277600
    h2_m = 0.247481
    se_f = 0.018616
    se_m = 0.018294
    z, p = z_test(h2_f, h2_m, se_f, se_m, tail='one')
    print(f'Heritability: {h2_f:.3f} (SE: {se_f:.3f}) vs {h2_m:.3f} (SE: {se_m:.3f})')
    print(f'z: {z:.3f}, p: {p:.3e}')