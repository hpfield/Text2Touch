import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import numpy as np

mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rc('font',family='sans-serif')

plt.style.use("bmh")
plt.rcParams.update({'font.size': 16})

# Sample data: replace this with your actual data
# Assuming 'data' is a list of rewards or performance metrics
root_directory = os.path.dirname(__file__)
directory = 'learning_curves_1'

# plot_type = 'curriculum'
# plot_type = 'reward'
plot_type = 'altogether'

data_to_plot = 'rot'
# data_to_plot = 'success'

axis = 'multi'
# axis = 'single'

# csv_file_list = [f'{data_to_plot}_wo_stable_curriculum_{axis}', f'{data_to_plot}_{axis}']
csv_file_list = [f'{data_to_plot}_angvel_{axis}_axis', f'{data_to_plot}_wo_stable_curriculum_{axis}', f'{data_to_plot}_{axis}']

label = ['w/o auxillary goal', 'w/o curriculum', 'ours']
# label = ['angvel reward', 'auxillary goal reward (ours)']

color = ['tab:red', 'tab:green', 'tab:blue']
plt.figure(figsize=(8, 6))

for i, csv_file in enumerate(csv_file_list):
    data_directory = os.path.join(root_directory, directory, plot_type, csv_file + '.csv')
    df = pd.read_csv(data_directory)

    # Compute moving average and standard deviation
    window_size = 100  # Adjust window size as needed
    rolling_mean = df['Value'].rolling(window=window_size).mean()
    rolling_std = df['Value'].rolling(window=window_size).std()
    step = df['Step']

    # Plotting
    plt.plot(step, rolling_mean, label=label[i], color=color[i])
    plt.fill_between(range(len(rolling_mean)), 
                    rolling_mean - rolling_std, 
                    rolling_mean + rolling_std, alpha=1.0)
    # plt.title('Moving Average Learning Curve with Standard Deviation')
    plt.xlabel('Training Samples')
    plt.ylabel('Average Rotation Count')
    # plt.ylabel('Average Goal Success')
    # plt.grid()
    legend = plt.legend(loc='upper left', prop={'size': 20})
    plt.xlim(0, 2500)
    plt.ylim(0, 2.0)
    # plt.tick_params(labelleft = False , 
    #             labelbottom = False, bottom = False)

legend.get_texts()[2].set_fontweight('extra bold')
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.yticks(np.arange(0, 2.0, 0.5))
# plt.yticks(np.arange(0, 18, 5.0))
plt.title('Multi-axis Rotation')

save_image_path = os.path.join(root_directory, directory, f'{plot_type}_{data_to_plot}_{axis}.png')
plt.savefig(save_image_path)

plt.show()