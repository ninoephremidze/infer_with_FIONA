"""Published SIDM constraints for Fig. sidm_probes_population (sigma/m vs <v>): the LIT table and citations of the
FIONA notebook 04 paper figure, with its flux-ratio entry patched to Gilman+26. Copied verbatim from
the scratch script sidm_collapse_bounds/plot_probes_collapse.py (the earlier non-population figure), which the
population figure exec'd.

LIT rows: (label, v_lo, v_hi [km/s], value or (lo, hi) [cm^2/g], kind, colour); kind 'ul' upper limit (hatched above),
'soft' soft upper limit (dashed), 'range' favoured range (filled), 'cond' conditional range (dashed outline).
"""
LIT = [  # copied from notebook 04 (cell 17): (label, v_lo, v_hi [km/s], value or (lo, hi) [cm^2/g], kind, colour)
    ('Bullet Cluster', 3500, 4500, 0.7, 'ul', 'tab:brown'),
    ('cluster mergers', 500, 4000, 2.0, 'soft', 'tab:olive'),
    ('cluster halo shapes', 1100, 1500, 1.0, 'soft', 'magenta'),
    ('cluster strong lensing', 1300, 1620, 0.13, 'ul', 'tab:red'),
    ('relaxed clusters', 1700, 2100, 0.35, 'ul', 'darkred'),
    ('relaxed groups', 1000, 1300, 1.1, 'ul', 'tab:orange'),
    ('clusters', 1000, 2100, (0.06, 0.28), 'range', 'tab:red'),
    ('groups', 1000, 1300, (0.3, 0.7), 'range', 'tab:orange'),
    ('dwarf/LSB rotation curves', 30, 200, (1.5, 2.5), 'range', 'tab:green'),
    ('too-big-to-fail', 40, 60, (0.5, 50.0), 'range', 'tab:cyan'),
    ('MW dSphs, gravothermal', 20, 60, (20.0, 150.0), 'range', 'tab:purple'),
    ('strong-lens flux ratios', 8, 12, (100.0, 1e4), 'cond', 'tab:gray'),   # Gilman+26 (JWST), as the paper figure
]
CITE = {'Bullet Cluster': 'Randall+08', 'cluster mergers': 'Harvey+15, Wittman+18', 'cluster halo shapes': 'Peter+13',
        'cluster strong lensing': 'Andrade+22', 'relaxed clusters': 'Sagunski+21', 'relaxed groups': 'Sagunski+21',
        'clusters': 'Kaplinghat+16, Sagunski+21', 'groups': 'Sagunski+21', 'dwarf/LSB rotation curves': 'Kaplinghat+16',
        'too-big-to-fail': 'Zavala+13, Elbert+15', 'MW dSphs, gravothermal': 'Correa 21',
        'strong-lens flux ratios': 'Gilman, Petraki+26'}
