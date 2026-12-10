import geopandas as gpd
import airfuse.utils as afu
import pycno

gpath = '../typical/outputs/20261109/AirFuse.2026-11-09T12Z_PM10.geojson'
gf = gpd.read_file(gpath)
ax = gf.plot(color=gf['fill'], figsize=(8, 4))
afu.colorbar_from_geo(gf, ax=ax, extend='both')
pycno.cno().drawstates(ax=ax)
ax.figure.savefig('AirFuse.2026-11-09T12Z_PM10.geojson.png')
