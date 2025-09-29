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
    # Compare sex-specific models MAE (image level) in UKB
    mae_f = 3.05
    se_f = 3.94
    mae_m = 3.09
    se_m = 4.00
    z, p = z_test(mae_f, mae_m, se_f, se_m, tail='two')
    print(f'UKB image-level MAE: {mae_f:.2f} (SE: {se_f:.2f}) vs {mae_m:.2f} (SE: {se_m:.2f})')
    print(f'z: {z:.3f}, p: {p:.3e}')
    # Compare sex-specific models MAE (subject level) in UKB
    mae_f = 2.92
    se_f = 3.76
    mae_m = 2.96
    se_m = 3.81
    z, p = z_test(mae_f, mae_m, se_f, se_m, tail='two')
    print(f'UKB subject-level MAE: {mae_f:.2f} (SE: {se_f:.2f}) vs {mae_m:.2f} (SE: {se_m:.2f})')
    print(f'z: {z:.3f}, p: {p:.3e}')
    # Compare MAE (image level) in RS
    mae_f = 3.3
    se_f = 4.08
    mae_m = 3.86
    se_m = 4.08
    z, p = z_test(mae_f, mae_m, se_f, se_m, tail='two')
    print(f'RS image-level MAE: {mae_f:.2f} (SE: {se_f:.2f}) vs {mae_m:.2f} (SE: {se_m:.2f})')
    print(f'z: {z:.3f}, p: {p:.3e}')
    # Compare MAE (subject level) in RS
    mae_f = 3.07
    se_f = 3.8
    mae_m = 3.61
    se_m = 3.76
    z, p = z_test(mae_f, mae_m, se_f, se_m, tail='two')
    print(f'RS subject-level MAE: {mae_f:.2f} (SE: {se_f:.2f}) vs {mae_m:.2f} (SE: {se_m:.2f})')
    print(f'z: {z:.3f}, p: {p:.3e}')
    # Compare RAG heritabilities
    h2_f = 0.277600
    h2_m = 0.247481
    se_f = 0.018616
    se_m = 0.018294
    z, p = z_test(h2_f, h2_m, se_f, se_m, tail='two')
    print(f'Heritability: {h2_f:.3f} (SE: {se_f:.3f}) vs {h2_m:.3f} (SE: {se_m:.3f})')
    print(f'z: {z:.3f}, p: {p:.3e}')