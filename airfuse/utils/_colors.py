__all__ = ['get_levels_and_colors', 'get_cmap_and_norm']
__doc__ = """
    Returns preloaded colors and levels or cmap and norm designed to match EPA
    accepted colorscales.
"""

_levels_and_colors = {}
inf = float('inf')
# EPA AQI Color Scale
aqicolors = (
    '#eeeeee', '#00e300', '#fefe00', '#fe7e00', '#fe0000', '#8e3f96',
    '#7e0023', '#7e0023'
)

_levels_and_colors['pm25', 'aqi_epa-454/b-18-007'] = dict(
    colors=aqicolors, levels=(-inf, 0, 12, 35.5, 55.5, 150.5, 250.5, 255, inf)
)
_levels_and_colors['pm25', 'aqi_epa-454/b-24-002'] = dict(
    colors=aqicolors, levels=(-inf, 0, 9, 35.5, 55.5, 125.5, 225.5, 325.4, inf)
)
_levels_and_colors['pm25', 'aqi'] = (
    _levels_and_colors['pm25', 'aqi_epa-454/b-24-002']
)
_levels_and_colors['pm25', 'ant_1h'] = dict(
    colors=(
        '#c8ffc8', '#00e400', '#007d00', '#ffffc8', '#ffff00', '#c8c800',
        '#ffbe78', '#ff7e00', '#c86400', '#ff6464', '#ff0000', '#c80000',
        '#c896c8', '#8f3f97', '#643264', '#7e0023', '#500019', '#32000f',
        '#000000'
    ),
    levels=(
        -inf, 3.0, 6.0, 9.1, 15.0, 25.0, 35.5, 40.0, 50.0, 55.5, 75.0, 100.0,
        125.5, 150.0, 200.0, 225.5, 325.0, 500.0, 750.0, inf
    )
)
_levels_and_colors['pm10', 'aqi'] = dict(
    colors=aqicolors,
    levels=(-inf, 0, 55, 155, 255, 355, 425, 604, inf)
)
# AirNowTech 1h Color Scale as of 2026-06-25
_levels_and_colors['pm10', 'ant_1h'] = dict(
    colors=(
        '#c8ffc8', '#00e400', '#007d00', '#ffffc8', '#ffff00', '#c8c800',
        '#ffbe78', '#ff7e00', '#c86400', '#ff6464', '#ff0000', '#c80000',
        '#c896c8', '#8f3f97', '#643264', '#7e0023', '#500019', '#32000f',
        '#000000'
    ),
    levels=(
        -inf, 10.0, 30.0, 55., 75.0, 125.0, 155.0, 175.0, 225.0, 255., 275.0,
        325.0, 355., 375.0, 400.0, 425., 605.0, 1000.0, 5000.0, inf
    )
)
_levels_and_colors['o3', 'aqi'] = dict(
    # EPA AQI Color Scale
    colors=aqicolors,
    levels=(-inf, 0, 54, 70, 85, 105, 200, 255, inf)  # ozone aqi cutpoints
)
# AirNowTech 1h Color Scale as of 2026-06-25
_levels_and_colors['o3', 'ant_1h'] = dict(
    colors=(
        '#c8ffc8', '#00e400', '#007d00', '#ffffc8', '#ffff00', '#c8c800',
        '#ffbe78', '#ff7e00', '#c86400', '#ff6464', '#ff0000', '#c80000',
        '#c896c8', '#8f3f97', '#643264', '#000000'
    ),
    edges=(
        -inf, 30, 45, 55, 60, 65, 71, 75, 80, 86, 90, 100, 106, 125, 175, 201,
        inf
    )
)
_levels_and_colors['ozone', 'aqi'] = _levels_and_colors['o3', 'aqi']
_levels_and_colors['ozone', 'ant_1h'] = _levels_and_colors['o3', 'ant_1h']


def get_levels_and_colors(spc, scale):
    """
    Returns preloaded colors and levels designed to match EPA accepted
    colorscales.

    Arguments
    ---------
    spc : str
        Species name (o3, ozone, pm25, pm10)
    scale : str
        aqi or ant_1h

    Returns
    -------
    cl : dict
        Dictionary with colors and levels
    """
    spc = spc.lower()
    scale = scale.lower()
    return _levels_and_colors[spc, scale]


def get_cmap_and_norm(spc, scale):
    """
    Returns preloaded cmap and norm options designed to match EPA accepted
    colorscales.

    Arguments
    ---------
    spc : str
        Species name (o3, ozone, pm25, pm10)
    scale : str
        aqi or ant_1h

    Returns
    -------
    cmap, norm : tuple
        cmap is matplotlib.cm.Colormap
        norm is a matplotlib.colors.BoundaryNorm
    """
    import matplotlib.colors as mc
    cl = get_levels_and_colors(spc, scale)
    start = 0
    end = None
    under = '#00000000'
    over = '#00000000'
    if cl['levels'][0] == -inf:
        under = cl['colors'][0]
        start += 1
    if cl['levels'][-1] == -inf:
        over = cl['colors'][-1]
        end = -1
    cmap, norm = mc.from_levels_and_colors(
        cl['colors'][start:end], cl['levels'][start:end]
    )
    cmap.set_under(under)
    cmap.set_over(over)
    return cmap, norm
