"""Checkpoint loading, OSGB grid helpers, and NWP file I/O."""
from __future__ import annotations


import torch

from downscale.models import ResidualEDM


def _remap_bn_to_norm(state_dict):
    new_sd = {}
    for k, v in state_dict.items():
        new_sd[k.replace(".bn1.", ".norm1.").replace(".bn2.", ".norm2.")] = v
    return new_sd


def load_regression_model(checkpoint_path, device, args):
    """Load RainUNet++ / regression stage of ResidualEDM."""
    model = ResidualEDM(
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        base_channels=args.base_channels,
        depth=args.depth,
        img_resolution=args.img_resolution,
        lr_resolution=args.lr_resolution,
        hr_mean_conditioning=getattr(args, "hr_mean_conditioning", False),
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
    elif "regression_net" in ckpt:
        sd = ckpt["regression_net"]
    else:
        sd = ckpt
    model.regression_net.load_state_dict(_remap_bn_to_norm(sd))
    print(f"Regression model loaded: {checkpoint_path}")
    model.eval()
    return model


from typing import Tuple

import numpy as np

OSGB_X_LEFT = -177720.2
OSGB_X_RIGHT = 833391.0
OSGB_Y_BOTTOM = -15992.8
OSGB_Y_TOP = 1355818.3


def create_coordinate_grids(data_shape: Tuple[int, int]):
    """Create OSGB cell-edge coordinates for pcolormesh."""
    x_left, x_right = OSGB_X_LEFT, OSGB_X_RIGHT
    y_bottom, y_top = OSGB_Y_BOTTOM, OSGB_Y_TOP
    nrows, ncols = data_shape

    def get_edges(arr):
        edges = np.zeros(len(arr) + 1)
        edges[1:-1] = (arr[:-1] + arr[1:]) / 2
        edges[0] = arr[0] - (arr[1] - arr[0]) / 2
        edges[-1] = arr[-1] + (arr[-1] - arr[-2]) / 2
        return edges

    x_centers = np.linspace(x_left, x_right, ncols)
    y_centers = np.linspace(y_top, y_bottom, nrows)
    return get_edges(x_centers), get_edges(y_centers)


from datetime import datetime
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import netCDF4
import pyproj
from scipy.interpolate import griddata

# NIMROD denormalization parameters
SQRT_MIN = 0.0
SQRT_MAX = 181.01657104492188

# OSGB coordinate range (consistent with NIMROD)
OSGB_X_LEFT = -177720.2
OSGB_X_RIGHT = 833391.0
OSGB_Y_BOTTOM = -15992.8
OSGB_Y_TOP = 1355818.3

# NIMROD target resolution (consistent with test data)
TARGET_HEIGHT = 1372  # height (number of rows, y direction)
TARGET_WIDTH = 1012   # Width (number of columns, x direction)

# SAL calculation parameters (default value, consistent with sal_metrics.py)
DEFAULT_THR_FACTOR = 1/15
DEFAULT_THR_QUANTILE = 0.95
DEFAULT_MIN_THRESHOLD = 0.1  # mm/h


# ============================================================================
# Auxiliary functions (reuse functions in calculate_ukv_metrics.py)
# ============================================================================

def create_osgb_grid():
    """Create OSGB coordinate grid (exactly consistent with NIMROD data)"""
    x_centers = np.linspace(OSGB_X_LEFT, OSGB_X_RIGHT, TARGET_WIDTH)
    y_centers = np.linspace(OSGB_Y_TOP, OSGB_Y_BOTTOM, TARGET_HEIGHT)
    return x_centers, y_centers


def to_mmh(normalized_data: np.ndarray) -> np.ndarray:
    """Denormalize NIMROD observations to mm/h

    Normalization process:
      1. x (mm/h) → x*32 (Nimrod internal unit)
      2. sqrt(x*32) = sqrt_val
      3. (sqrt_val - SQRT_MIN)/(SQRT_MAX - SQRT_MIN)*2 - 1 → [-1, 1]

    Denormalization (this function):
      1. [-1,1] → sqrt_val = sqrt(x*32)
      2. sqrt_val^2 = x*32
      3. /32 → x mm/h ← /32 is only done once, there is no repetition here

    Note: UKV data does not use this function, UKV via convert_units()
    mm/h is obtained directly from kg/m²/s (×3600) or m/s (×3600000) without /32.

    Args:
        normalized_data: normalized data (range [-1, 1])

    Returns:
        rainfall: denormalized rainfall data (mm/h)"""
    # Step 1: [-1,1] → sqrt_val
    sqrt_data = (normalized_data + 1.0) / 2.0 * (SQRT_MAX - SQRT_MIN) + SQRT_MIN
    # Step 2-3: sqrt_val^2 = x*32 → /32 = x mm/h (/32 is the only one)
    rainfall = sqrt_data ** 2 / 32.0
    rainfall = np.maximum(rainfall, 0.0)
    return rainfall


def convert_units(data: np.ndarray, units: str) -> np.ndarray:
    """Convert units to mm/h"""
    units_lower = units.lower().replace(' ', '').replace('⁻', '-').replace('¹', '1').replace('^', '')
    
    if 'mm' in units_lower and ('h' in units_lower or 'hour' in units_lower):
        return data
    
    is_ms1 = ('m' in units_lower and ('s-1' in units_lower or 's⁻¹' in units_lower)) and 'kg' not in units_lower
    is_ms = units_lower == 'm/s' or units_lower == 'ms'
    
    if is_ms1 or is_ms:
        return data * 3600000.0
    
    if 'kg' in units_lower and ('m-2' in units_lower or 'm⁻²' in units_lower) and ('s-1' in units_lower or 's⁻¹' in units_lower):
        return data * 3600.0
    
    raise ValueError(f"Unknown unit '{units}', cannot be safely converted to mm/h")


def load_ukv_data(nc_file: Path):
    """Load precipitation_rate data from UKV NetCDF file"""
    with netCDF4.Dataset(nc_file, 'r') as ds:
        var_name = None
        for candidate_var in ['lwe_precipitation_rate', 'precipitation_rate']:
            if candidate_var in ds.variables:
                var_name = candidate_var
                break
        
        if var_name is None:
            available_vars = [v for v in ds.variables.keys() 
                           if v not in ['time', 'projection_x_coordinate', 
                                       'projection_y_coordinate', 'projection_y_coordinate_bnds',
                                       'projection_x_coordinate_bnds', 'latitude', 
                                       'longitude', 'x', 'y', 'forecast_period',
                                       'forecast_reference_time', 'lambert_azimuthal_equal_area']]
            raise ValueError(f"in file{nc_file}Precipitation rate variable not found in . Available variables:{available_vars}")
        
        data = ds.variables[var_name][:]
        
        # Handling Dimensions
        if len(data.shape) == 3:
            data = data[0, :, :]
        elif len(data.shape) == 4:
            data = data[0, 0, :, :]
        elif len(data.shape) == 2:
            pass
        else:
            raise ValueError(f"Unsupported data dimensions:{data.shape}")
        
        # Get coordinate information
        coords = {}
        coord_info = {}
        
        if 'projection_x_coordinate' in ds.variables:
            coords['x'] = ds.variables['projection_x_coordinate'][:]
            coord_info['x_var'] = 'projection_x_coordinate'
        elif 'x' in ds.variables:
            coords['x'] = ds.variables['x'][:]
            coord_info['x_var'] = 'x'
        
        if 'projection_y_coordinate' in ds.variables:
            coords['y'] = ds.variables['projection_y_coordinate'][:]
            coord_info['y_var'] = 'projection_y_coordinate'
        elif 'y' in ds.variables:
            coords['y'] = ds.variables['y'][:]
            coord_info['y_var'] = 'y'
        
        # Get projection information
        projection_vars = ['lambert_azimuthal_equal_area', 'projection']
        for proj_name in projection_vars:
            if proj_name in ds.variables:
                proj_var = ds.variables[proj_name]
                if hasattr(proj_var, 'grid_mapping_name'):
                    coord_info['projection'] = proj_var.grid_mapping_name
                elif hasattr(proj_var, 'name'):
                    coord_info['projection'] = proj_var.name
                else:
                    coord_info['projection'] = proj_name
                
                if 'lambert' in str(proj_name).lower() or 'azimuthal' in str(proj_name).lower():
                    if hasattr(proj_var, 'longitude_of_projection_origin'):
                        coord_info['lon_0'] = float(proj_var.longitude_of_projection_origin)
                    if hasattr(proj_var, 'latitude_of_projection_origin'):
                        coord_info['lat_0'] = float(proj_var.latitude_of_projection_origin)
                    if hasattr(proj_var, 'false_easting'):
                        coord_info['false_easting'] = float(proj_var.false_easting)
                    if hasattr(proj_var, 'false_northing'):
                        coord_info['false_northing'] = float(proj_var.false_northing)
                break
        
        units = ds.variables[var_name].getncattr('units') if hasattr(ds.variables[var_name], 'units') else 'unknown'
        
        return data, var_name, coords, units, coord_info


# Global cache: avoid duplicate creation of target grids and coordinate converters
_osgb_target_grid_cache = None
_transformer_cache = {}

# Global mask cache: avoid repeated loading of mask files
_mask_cache = None
_mask_file_path = None


def _get_osgb_target_grid():
    """Get OSGB target grid (cached, only created once)"""
    global _osgb_target_grid_cache
    if _osgb_target_grid_cache is None:
        x_osgb_target, y_osgb_target = create_osgb_grid()
        X_osgb_target, Y_osgb_target = np.meshgrid(x_osgb_target, y_osgb_target)
        target_points = np.column_stack([X_osgb_target.flatten(), Y_osgb_target.flatten()])
        _osgb_target_grid_cache = {
            'x': x_osgb_target,
            'y': y_osgb_target,
            'X': X_osgb_target,
            'Y': Y_osgb_target,
            'points': target_points
        }
    return _osgb_target_grid_cache


def _get_transformer(coord_info: dict):
    """Get coordinate converter (cached by projection parameters)"""
    lon_0 = coord_info.get('lon_0', -2.5)
    lat_0 = coord_info.get('lat_0', 54.9)
    false_easting = coord_info.get('false_easting', 0)
    false_northing = coord_info.get('false_northing', 0)
    cache_key = (lon_0, lat_0, false_easting, false_northing)
    
    if cache_key not in _transformer_cache:
        lambert_crs = pyproj.CRS.from_dict({
            'proj': 'laea',
            'lon_0': lon_0,
            'lat_0': lat_0,
            'x_0': false_easting,
            'y_0': false_northing,
            'ellps': 'WGS84',
            'units': 'm',
        })
        osgb_crs = pyproj.CRS.from_epsg(27700)
        transformer = pyproj.Transformer.from_crs(lambert_crs, osgb_crs, always_xy=True)
        _transformer_cache[cache_key] = transformer
    
    return _transformer_cache[cache_key]


def _get_ukv_coords_in_osgb(coords: dict, coord_info: dict):
    """Get the position of UKV coordinates in the OSGB coordinate system"""
    transformer = _get_transformer(coord_info)
    x_ukv = coords['x']
    y_ukv = coords['y']
    X_ukv, Y_ukv = np.meshgrid(x_ukv, y_ukv)
    X_osgb_ukv, Y_osgb_ukv = transformer.transform(X_ukv.flatten(), Y_ukv.flatten())
    X_osgb_ukv = X_osgb_ukv.reshape(X_ukv.shape)
    Y_osgb_ukv = Y_osgb_ukv.reshape(Y_ukv.shape)
    
    return {
        'X_osgb': X_osgb_ukv,
        'Y_osgb': Y_osgb_ukv,
        'points': np.column_stack([X_osgb_ukv.flatten(), Y_osgb_ukv.flatten()])
    }


def reproject_ukv_to_osgb(data: np.ndarray, coords: dict, coord_info: dict) -> np.ndarray:
    """Reproject UKV data from Lambert Azimuthal Equal Area projection to OSGB coordinate system"""
    target_grid = _get_osgb_target_grid()
    target_points = target_grid['points']
    ukv_coords_osgb = _get_ukv_coords_in_osgb(coords, coord_info)
    points = ukv_coords_osgb['points']
    values = data.flatten()
    
    valid_mask = ~np.isnan(values)
    if not np.all(valid_mask):
        points = points[valid_mask]
        values = values[valid_mask]
    
    data_osgb = griddata(points, values, target_points, method='linear')
    data_osgb = data_osgb.reshape(TARGET_HEIGHT, TARGET_WIDTH)
    
    nan_mask = np.isnan(data_osgb)
    if np.any(nan_mask):
        data_nearest = griddata(points, values, target_points, method='nearest')
        data_nearest = data_nearest.reshape(TARGET_HEIGHT, TARGET_WIDTH)
        data_osgb[nan_mask] = data_nearest[nan_mask]
    
    return data_osgb


def parse_timestamp_to_ukv_path(timestamp_str: str) -> tuple:
    """Parse timestamp and convert to UKV file path format"""
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d_%H%M%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d_%H%M",
    ]
    
    dt = None
    for fmt in formats:
        try:
            dt = datetime.strptime(timestamp_str, fmt)
            break
        except ValueError:
            continue
    
    if dt is None:
        raise ValueError(f"Unable to parse timestamp format:{timestamp_str}")
    
    year_month = dt.strftime("%Y_%m")
    day = dt.strftime("%d")
    hour = dt.strftime("%H")
    
    return year_month, day, hour


def find_ukv_file(ukv_data_dir: Path, tplus: str, year_month: str, day: str, hour: str) -> Path:
    """Find UKV file path"""
    nc_file = ukv_data_dir / tplus / year_month / day / f"{hour}_precipitation_rate.nc"
    
    if not nc_file.exists():
        raise FileNotFoundError(f"UKV file does not exist:{nc_file}")
    
    return nc_file


def load_nimrod_from_test(test_data_dir: str, idx: int) -> tuple:
    """Load NIMROD data and timestamps from test data"""
    test_dir = Path(test_data_dir)
    test_files = sorted(test_dir.glob("*test*.h5"))
    
    if not test_files:
        raise FileNotFoundError(f"No test files found in {test_data_dir}")
    
    current_idx = 0
    for test_file in test_files:
        with h5py.File(test_file, 'r') as f:
            n_samples = f['targets'].shape[0]
            if current_idx <= idx < current_idx + n_samples:
                local_idx = idx - current_idx
                nimrod_norm = f['targets'][local_idx]
                
                if 'timestamps' in f:
                    timestamp_bytes = f['timestamps'][local_idx]
                    if isinstance(timestamp_bytes, bytes):
                        timestamp_str = timestamp_bytes.decode('utf-8')
                    else:
                        timestamp_str = str(timestamp_bytes)
                else:
                    raise ValueError(f"document{test_file}There is no 'timestamps' field in")
                
                return nimrod_norm, timestamp_str
            
            current_idx += n_samples
    
    raise IndexError(f"Index {idx} out of range")

# Aliases used by composite / RAPSD scripts
parse_timestamp = parse_timestamp_to_ukv_path


MAX_UKV_CACHE = 20


def load_ukv_mmh(nc_file: Path, cache: dict) -> np.ndarray:
    """Load UKV NetCDF, convert to mm/h, reproject to OSGB (LRU-cached)."""
    k = str(nc_file)
    if k in cache:
        return cache[k]
    data, _var, coords, units, coord_info = load_ukv_data(nc_file)
    data_mmh = convert_units(data, units)
    del data
    out = reproject_ukv_to_osgb(data_mmh, coords, coord_info)
    del data_mmh
    if len(cache) >= MAX_UKV_CACHE:
        oldest_key = next(iter(cache))
        del cache[oldest_key]
    cache[k] = out
    return out
