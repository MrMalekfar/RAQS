"""Draw declared stationary model responses in cyclic MHz and physical units."""

import numpy as np


def create_literature_figures(report, result):
    import matplotlib.pyplot as plt

    figures = {}
    for analysis in report['analyses']:
        name = analysis['name']
        output = result['analyses'][name]
        if analysis['kind'] == 'angle_spectrum':
            figures[f'fig_literature_{name}'] = _angle_figure(name, output)
            continue
        x = output['axis_rad_per_us'] / (2 * np.pi)
        xlabel = analysis['axis'].replace('_', ' ').capitalize() + ' / 2π [MHz]'
        title = name.replace('_', ' ')
        figure, panels = plt.subplots(2, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
        if analysis['kind'] == 'spectrum':
            panels[0].plot(x, output['absorption_per_rabi'], color='#1f648f')
            panels[0].set_ylabel('−Im(ρ₁₂ / Ωp) [µs/rad]')
            panels[1].plot(x, output['normalized_coherence_rho12'].real, color='#a45228')
            panels[1].set_ylabel('Re(ρ₁₂ / Ωp) [µs/rad]')
        else:
            roots = output['poles_rad_per_us'] / (2 * np.pi)
            # The eigenvalues have no persistent branch identity.
            panels[0].scatter(np.broadcast_to(x[:, None], roots.shape), roots.real, s=9, color='#1f648f')
            panels[1].scatter(np.broadcast_to(x[:, None], roots.shape), roots.imag, s=9, color='#a45228')
            axis = analysis['pole_axis'].replace('_', ' ')
            panels[0].set_ylabel(f'Re({axis} pole / 2π) [MHz]')
            panels[1].set_ylabel(f'Im({axis} pole / 2π) [MHz]')
        panels[1].set_xlabel(xlabel)
        for panel in panels:
            panel.grid(alpha=.22)
        figure.suptitle(title)
        figures[f'fig_literature_{name}'] = figure
    return figures


def _angle_figure(name, output):
    import matplotlib.pyplot as plt
    figure, panels = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    angles = output['axis_deg']
    for i, angle in enumerate(angles):
        refined_x = output[f'angle_{i}_refined_detuning_rad_per_us']/(2*np.pi)
        panels[0, 0].plot(refined_x, output[f'angle_{i}_refined_contrast'], label=f'{angle:g}°')
    panels[0, 0].legend(fontsize=8, ncol=2)
    panels[0, 0].set(xlabel='Detuning / 2π [MHz]', ylabel='Transmission contrast')
    panels[0, 1].plot(angles, output['relative_peak_height'], 'o')
    panels[0, 1].set(ylabel='Relative EIT peak height')
    panels[1, 0].plot(angles, output['fwhm_mhz'], 'o')
    panels[1, 0].set(ylabel='FWHM [MHz]')
    panels[1, 1].plot(angles, output['overlap_fraction'], 'o')
    panels[1, 1].set(ylabel='Overlap volume fraction')
    for panel in (panels[0, 1], panels[1, 0], panels[1, 1]):
        panel.set_xlabel('Declared angle [deg]')
    for panel in panels.flat:
        panel.grid(alpha=.22)
    figure.suptitle(name.replace('_', ' '))
    return figure
