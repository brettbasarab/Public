# Precip Verification Processor: EXCEED Project Use Case

## Introduction
EXCEED verification works just like the demo in the main README file, but the temporal resolution is three hourly. Additionally, there are some challenges with handling the large number of datasets and plotting them properly on the multi-panel plots. See examples below.

## Getting started
At the top of one of the EXCEED-specific yaml files, edit:
input_dir: contains subdirectories (one for each dataset being used) which contain individual netCDF files
output_dir: desired location of plots/ and stats/ output subdirectories; the code will create these subdirectories if they don't yet exist.
user_dir: <first_initial><last_name> on PSL Linux servers, e.g., bbasarab

Run the code in interactive mode; pass the yaml file as an argument to verify_precip.py. Note some convenient additions to the yaml file like `fig_output_label: "EXCEED"`. This allows for figure output names to just include "EXCEED" rather than the default, which would be an unwieldy string of the 20+ dataset names evaluated for this project!
```
python -i ./verify_precip.py ./verify_precip.EXCEED.California.03.yaml
```
As the yaml file is currently configured, no calculations or plots will actually be made, until you run the commands in the interactive Python interpreter, below.

## Calculate and plot 264-hour accumulated precipitation for the 1996-1997 California case
Note the useful "how to" methods that match the name of the actual method but start with "how_to". These print a basic usage statement (list of arguments and some helpful notes).

```
# Create total precip accumulation DataArrays, contained in the Python dictionary sum_dict and also verif.summed_dict
sum_dict = verif.get_summed_data()

 # Create precip plot levels appropriate for 264-hour precipitation
plot_cmap, plot_levels, color_list = ppu.create_precip_plot_levels(temporal_res = 264, version = 2)

# Make the plot levels greater (this is often necessary for the EXCEED cases because precip amounts are often so high).
plot_levels *= 1.5

 # 24 datasets!
verif.num_datasets

# Note the trial and error to find the right figure size.
# You can now adjust the title size on each subplot via subplot_title_fontsize,
# useful for large 'postage-stamp' style multi-panel plots.
# For these postage-stamp plots, it's useful to specify subplot_layout as a tuple (x, y)
# where x = number of rows of subplots; y = number of columns of subplots. 
verif.how_to_plot_cmap_multi_panel()
verif.plot_cmap_multi_panel(sum_dict, subplot_layout = (4, 6), plot_levels = plot_levels, plot_cmap = plot_cmap, subplot_title_fontsize = 12, cbar_tick_labels_rotation = 75, figsize = (18, 7))
verif.plot_cmap_multi_panel(sum_dict, subplot_layout = (4, 6), plot_levels = plot_levels, plot_cmap = plot_cmap, subplot_title_fontsize = 12, cbar_tick_labels_rotation = 75, figsize = (15, 7))
verif.plot_cmap_multi_panel(sum_dict, subplot_layout = (4, 6), plot_levels = plot_levels, plot_cmap = plot_cmap, subplot_title_fontsize = 8, cbar_tick_labels_rotation = 75, figsize = (15, 7))
verif.plot_cmap_multi_panel(sum_dict, subplot_layout = (4, 6), plot_levels = plot_levels, plot_cmap = plot_cmap, subplot_title_fontsize = 8, cbar_tick_labels_rotation = 75, figsize = (14, 7))
verif.plot_cmap_multi_panel(sum_dict, subplot_layout = (4, 6), plot_levels = plot_levels, plot_cmap = plot_cmap, subplot_title_fontsize = 8, cbar_tick_labels_rotation = 75, figsize = (13, 7))
```

## Calculate and plot 72-hour accumulated precipitation and 3-hourly PDF for the 2010 Nashville case
```
# Calculate 72-hour accumulated precipitation and create plot levels
sum_dict = verif.get_summed_data()
plot_cmap, plot_levels, color_list = ppu.create_precip_plot_levels(temporal_res = 72, version = 2)
plot_levels *= 2.5

# Total precipitation postage-stamp plots
verif.plot_cmap_multi_panel(verif.summed_dict, plot_cmap = plot_cmap, plot_levels = plot_levels, subplot_layout = (4, 6), subplot_title_fontsize = 10, figsize = (15, 7))

# Total precipitation errors (from AORC)
verif.plot_cmap_multi_panel_errors(verif.summed_dict, plot_cmap = plot_cmap, plot_levels = plot_levels, subplot_layout = (4, 6), subplot_title_fontsize = 8, figsize = (15, 7), cbar_tick_labels_fontsize = 8, error_levels = np.arange(-140, 180, 40), cbar_tick_labels_rotation = 10)

# PDF (probability density function)
verif.plot_pdf(fontsize = 12)
```
