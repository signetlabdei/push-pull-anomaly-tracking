import numpy as np
import pandas as pd
import common as cmn
import os
import matplotlib.pyplot as plt

import pull_misspec_analysis_kalman

cmn.latex_look(plt)

# Pull folder
folder = cmn.phy_folder
prefix = "coexistence_benchmark_realistic_kalman_"
schemes = ['PPSPPS', 'MAFMAF', 'FSAMAF', 'FSACRA', 'AFSAMAF']
csv_columns = ["aoii_99", "mse_avg"]
suffix = "_bler1"



new_df = pd.DataFrame()

for scheme in schemes:
    data = pd.read_csv(os.path.join(folder, prefix + scheme + suffix + ".csv"))[csv_columns].to_numpy()
    new_df[scheme + "_aoii_99"] = data[:, 0]
    new_df[scheme + "_mse_avg"] = data[:, 1]

filename = os.path.join(folder, f"realistic_results{suffix}.csv")
new_df.insert(0, "P", np.arange(2, 19))
new_df.to_csv(filename, index=False)