'''
Compute mean and standard devitation of RGB channels for images in a directory.

Bash command:
nice nohup python3.8 -u compute_img_rgb.py >> ./out/compute_img_rgb.out &
'''

import os
import cv2
import pandas as pd
import numpy as np

def compute_rgb_stats(img_dir, out_path):
    df = pd.DataFrame(columns=['filename', 'red_mean', 'red_std', 'green_mean', 'green_std', 'blue_mean', 'blue_std', 'intensity_mean', 'intensity_std'])
    for filename in os.listdir(img_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(img_dir, filename)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                df.loc[len(df)] = [
                    filename,
                    img[:, :, 0].mean(), img[:, :, 0].std(),
                    img[:, :, 1].mean(), img[:, :, 1].std(),
                    img[:, :, 2].mean(), img[:, :, 2].std(),
                    np.mean(img), np.std(img)
                ]
            else:
                print(f'Warning: Could not read image {filename}. Skipping.')
        else:
            print(f'Skipping non-image file: {filename}')
    print(f'Mean of all red channels: {df["red_mean"].mean()}')
    print(f'Mean of all green channels: {df["green_mean"].mean()}')
    print(f'Mean of all blue channels: {df["blue_mean"].mean()}')
    print(f'Mean of all intensities: {df["intensity_mean"].mean()}')
    df.to_csv(out_path, index=False)
    print(f'RGB statistics saved to {out_path}')

if __name__ == '__main__':
    img_dir = '/NVME/decrypted/ukbb/fundus/raw/CLRIS_cropped'
    out_path = '/SSD/home/cbg/fundus/rgb_stats.csv'
    compute_rgb_stats(img_dir, out_path)