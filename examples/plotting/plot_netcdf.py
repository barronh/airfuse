import pycno
import airfuse.utils as afu
import xarray as xr

ncpath = '../typical/outputs/20261210/AirFuse.2026-12-10T14Z_Ozone.nc'
ds = xr.open_dataset(ncpath)
cmap, norm = afu.get_cmap_and_norm('o3', 'aqi')
qm = ds['mod_bbc'].plot(cmap=cmap, norm=norm)
pycno.cno(ds.crs_proj4).drawstates(resnum=1, ax=qm.axes)
qm.figure.savefig('AirFuse.2026-12-10T14Z_Ozone.nc_mod_bbc.png')