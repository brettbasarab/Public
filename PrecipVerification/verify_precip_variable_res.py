#!/usr/bin/env python

import argparse
import datetime as dt
import numpy as np
import os
import precip_data_processors as pdp
import precip_plotting_utilities as ppu
import precip_verification_processor as pvp
import sys
import utilities as utils
import xarray as xr
import yaml

utils.suppress_warnings()

# For 4-panel plot with AORC, CONUS404, NestedReplay and ERA5 or Replay, 
# use plot_levels *= 2.5 and figsize = (13, 9) for Nashville flood case.

parser = argparse.ArgumentParser()
parser.add_argument("yaml_fpath", 
                    help = "Path to yaml file containing verification configuration")
parser.add_argument("--plot_total", dest = "plot_total", default = False, action = "store_true",
                    help = "Set to plot total accumulated precip over specified time period rather each hourly amount")
parser.add_argument("--plot_each_time_step", dest = "plot_each_time_step", default = False, action = "store_true",
                    help = "Set to plot accumulated precipitation at each time step over the evaluation period")
parser.add_argument("--read_processed_data_directly", dest = "read_processed_data_directly", default = False, action = "store_true",
                    help = "Set to by-pass use of precip_data_processors.py and read formatted data directly; useful for EXCEED project")
args = parser.parse_args()

# Parse yaml file
if not(os.path.exists(args.yaml_fpath)):
    print(f"Error: yaml file path {args.yaml_fpath} does not exist")
    sys.exit(1)
with open(args.yaml_fpath, "r") as f:
    yaml_data = yaml.load(f, Loader = yaml.FullLoader)

start_dt_str = yaml_data["start_dt_str"] 
end_dt_str = yaml_data["end_dt_str"]
start_dt = dt.datetime.strptime(start_dt_str, "%Y%m%d.%H")
end_dt = dt.datetime.strptime(end_dt_str, "%Y%m%d.%H")
region = list(yaml_data["regions_info"].keys())[0]
region_info = yaml_data["regions_info"][region]
temporal_res = yaml_data["temporal_res"]
data_names = yaml_data["data_names"]

input_dir = yaml_data["input_dir"]
if (input_dir is None) and (args.read_processed_data_directly):
    print(f"Error: Must specify input directory in yaml file if --read_processed_data_directly flag is set") 
    sys.exit(1)

try:
    output_dir = yaml_data["output_dir"]
except KeyError:
    output_dir = None

try:
    user_dir = yaml_data["user_dir"]
except KeyError:
    user_dir = "bbasarab"

# Construct DataArray dictionary
# Precip data in netCDF files already exists in format needed for verification. Read netCDFs directly,
# bypassing using of PrecipDataProcessor classes 
da_dict = {}
if args.read_processed_data_directly:
    for data_name in data_names: 
        if (data_name == "AORC") or (data_name == "ERA5") or (data_name == "Replay") or ("20CRv3" in data_name):
            grid_str = pdp.set_grid_name_for_file_names("native")
        else:
            grid_str = pdp.set_grid_name_for_file_names("AORC") 
        data_name_str = f"{data_name}.{grid_str}.{temporal_res:02d}_hour_precipitation"

        nc_dir = os.path.join(input_dir, data_name_str) 
        print(f"Reading {data_name} data from {nc_dir}")
        if not(os.path.exists(nc_dir)):
            print(f"Error: Input directory {nc_dir} does not exist")
            sys.exit(1)

        # FIXME: Read in just selected dates
        ds = xr.open_mfdataset(os.path.join(nc_dir, "*.nc")) 
        da = ds[f"precipitation_{temporal_res:02d}_hour"].sel(period_end_time = slice(start_dt.strftime(utils.full_date_format_str),
                                                                                           end_dt.strftime(utils.full_date_format_str)))
        da_dict[data_name] = da
# Create precip DataArrays using PrecipDataProcessors classes in precip_data_processors.py
else:
    # 3-hourly data and period beginning; adjust start and end times accordingly
    # Get one additional earlier time so have sufficient data from which to temporally interpolate
    if args.plot_total:
        era5_start_dt = start_dt - dt.timedelta(hours = 1)
        replay_start_dt = start_dt + dt.timedelta(hours = 2)

    if args.plot_each_time_step:
        era5_start_dt = start_dt - dt.timedelta(hours = 4)
        replay_start_dt = start_dt + dt.timedelta(hours = 2)

    era5_end_dt = end_dt - dt.timedelta(hours = 3)
    replay_end_dt = end_dt

    for data_name in data_names: 
        match data_name:
            case "AORC":
                processor = pdp.AorcDataProcessor(start_dt_str, end_dt_str, region = region) 
                da = processor.get_precip_data(load = True, temporal_res = temporal_res)
            case "CONUS404": 
                processor = pdp.CONUS404DataProcessor(start_dt_str, end_dt_str, region = region) 
                da = processor.get_precip_data(load = True, temporal_res = temporal_res)
            case "NestedReplay":
                processor = pdp.NestedReplayDataProcessor(start_dt_str, end_dt_str, region = region) 
                da = processor.get_precip_data(load = True, temporal_res = temporal_res)
            case "20CRv3":
                print(f"Processing of {data_name} data is not implemented yet")
                sys.exit(0)
            case "ERA5":
                processor = pdp.ERA5DataProcessor(era5_start_dt.strftime("%Y%m%d.%H"), era5_end_dt.strftime("%Y%m%d.%H"), region = region)
                da = processor.get_precip_data(load = True)
            case "Replay":
                processor = pdp.ReplayDataProcessor(replay_start_dt.strftime("%Y%m%d.%H"), replay_end_dt.strftime("%Y%m%d.%H"), region = region)
                da = processor.get_precip_data(load = True)
            case _:
                print(f"Don't not how to read and process {data_name} data")
                sys.exit(0)

        da_dict[data_name] = da

# Temporally interpolate ERA5 3-hourly data to hourly
# Put in loop in case we don't have ERA5 data: in this case this step will just be skipped 
truth_data_name = "AORC"
for data_name, da in da_dict.items():
    if ( (data_name == "ERA5") or (data_name == "Replay") or (data_name == "20CRv3") ) and args.plot_each_time_step: # Interpolate 3-hourly ERA5 or Replay data to hourly 
        print(f"Temporally interpolating 3-hourly {data_name} data to hourly")
        da_dict[data_name] = da.interp(period_end_time = da_dict[truth_data_name].period_end_time)

        pdp.add_attributes_to_data_array(da,
                                         short_name = "01-hour precipitation",
                                         long_name = "Precipitation accumulated over the prior hour",
                                         interval_hours = 1)

# Instantiate PrecipVerificationProcessor class with USE_EXTERNAL_DA_DICT = True
verif = pvp.PrecipVerificationProcessor(start_dt_str, end_dt_str,
                                        LOAD_DATA = False,
                                        USE_EXTERNAL_DA_DICT = True,
                                        external_da_dict = da_dict,   
                                        data_names = data_names, 
                                        truth_data_name = truth_data_name, 
                                        region = region,
                                        region_info = region_info, 
                                        fig_output_label = yaml_data["fig_output_label"],
                                        user_dir = user_dir, 
                                        output_dir = output_dir,
                                        temporal_res = temporal_res)

if args.plot_total:
    plot_cmap, plot_levels, color_list = ppu.create_precip_plot_levels(temporal_res = verif.num_valid_times * verif.temporal_res, version = 2)
    verif.plot_cmap_multi_panel(data_dict = verif.get_summed_data(), plot_levels = plot_levels, plot_cmap = plot_cmap)

if args.plot_each_time_step:
    plot_cmap, plot_levels, color_list = ppu.create_precip_plot_levels(temporal_res = temporal_res, version = 2)
    verif.plot_cmap_multi_panel(data_dict = verif.da_dict, plot_levels = plot_levels, plot_cmap = plot_cmap) 
