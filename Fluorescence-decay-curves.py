# -*- coding: utf-8 -*-
"""
Created on Mon Jan 19 15:57:51 2026

@author: LH
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import ttest_ind


def process_data(rd, data, control_all, exclude_cycles=None):
    """
    Process data: compute means, SDs, log10 means, and log10 SDs
    for all and filtered cycles.

    Args:
        rd (list): List of cycle numbers.
        data (list): Replicates × cycles.
        control_all (list): All pooled control values.
        exclude_cycles (list, optional): Cycles excluded from fitting.

    Returns:
        dict: Statistics for full and filtered data.
    """
    exclude_cycles = exclude_cycles or []

    filtered_indices = [
        i for i, r in enumerate(rd) if r not in exclude_cycles
    ]
    filtered_rd = [rd[i] for i in filtered_indices]
    filtered_data = [
        [data[j][i] for i in filtered_indices]
        for j in range(len(data))
    ]

    # Full data (for plotting and t-tests)
    full_data = np.array(data)
    full_means = np.mean(full_data, axis=0)
    full_stds = np.std(full_data, axis=0, ddof=1)

    full_log_means = np.log10(full_means)
    full_log_stds = (
        full_stds / (full_means * np.log(10))
    )  # delta-method approximation

    # Filtered data (for fitting)
    filtered_means = np.mean(filtered_data, axis=0)
    filtered_stds = np.std(filtered_data, axis=0, ddof=1)

    # Control statistics
    control_mean = np.mean(control_all)
    control_std = np.std(control_all, ddof=1)

    control_log_mean = np.log10(control_mean)
    control_log_upper = np.log10(control_mean + 3 * control_std)
    control_log_lower = np.log10(
        control_mean - 3 * control_std
        if control_mean - 3 * control_std > 0 else 1e-10
    )

    return {
        'full_means': full_means,
        'full_stds': full_stds,
        'full_log_means': full_log_means,
        'full_log_stds': full_log_stds,
        'filtered_means': filtered_means,
        'filtered_stds': filtered_stds,
        'control_mean': control_mean,
        'control_std': control_std,
        'control_log_mean': control_log_mean,
        'control_log_upper': control_log_upper,
        'control_log_lower': control_log_lower,
        'filtered_rd': filtered_rd,
        'filtered_data': filtered_data,
    }


def fit_exp_decay(
    rd,
    means,
    stds,
    initial_guess,
    control_mean,
    max_cycles=70,
):
    """
    Fit exponential decay model:
        y = A * exp(-k * x) + C
    """
    def exp_decay(x, A, k):
        return A * np.exp(-k * x) + control_mean

    bounds = ([0, 0], [np.inf, np.inf])  # A > 0, k > 0

    try:
        popt, pcov = curve_fit(
            exp_decay,
            rd,
            means,
            p0=initial_guess,
            sigma=stds,
            absolute_sigma=True,
            bounds=bounds,
        )

        A, k = popt
        perr = np.sqrt(np.diag(pcov))

        x_fit = np.linspace(0, max_cycles, 200)
        y_fit = exp_decay(x_fit, *popt)
        log_y_fit = np.log10(y_fit)

        return {
            'A': A,
            'k': k,
            'perr': perr,
            'x_fit': x_fit,
            'y_fit': y_fit,
            'log_y_fit': log_y_fit,
            'success': True,
        }

    except RuntimeError as e:
        return {
            'success': False,
            'error': f'Fitting failed: {str(e)}',
        }


def perform_ttests(rd, data, control_all):
    """
    Perform Welch's t-test for each cycle vs control.
    """
    data_transposed = np.array(data).T

    t_stats = []
    p_values = []

    for i in range(len(rd)):
        t_stat, p_val = ttest_ind(
            data_transposed[i],
            control_all,
            equal_var=False,
        )
        t_stats.append(t_stat)
        p_values.append(p_val)

    return {
        't_stats': t_stats,
        'p_values': p_values,
    }


def find_intersection(A, k, control_mean, control_std, n_sd=3):
    """
    Find intersection of fitted curve with control + n SD.
    """
    target_y = control_mean + n_sd * control_std

    if A <= 0 or k <= 0 or (target_y - control_mean) / A <= 0:
        return float('inf'), None

    x_target = -np.log((target_y - control_mean) / A) / k
    y_target = np.log10(target_y)

    return x_target, y_target


def save_plot(fig, output_file, dpi=600):
    """Save figure to file."""
    fig.savefig(
        output_file,
        dpi=dpi,
        bbox_inches='tight',
    )
    print(f'Plot saved to {output_file} at {dpi} DPI')


def plot_conditions(
    conditions_data,
    colors,
    control_data,
    output_file=None,
):
    """
    Plot bars, fitted curves, control band, and intersections.
    """
    fig = plt.figure(figsize=(12, 6))

    n_conditions = len(conditions_data)
    bar_width = 0.8 / n_conditions
    offsets = np.linspace(
        -bar_width * (n_conditions - 1) / 2,
        bar_width * (n_conditions - 1) / 2,
        n_conditions,
    )

    # Bars + error bars
    for (cond_name, cond), offset, color in zip(
        conditions_data.items(),
        offsets,
        colors.values(),
    ):
        rd = cond['rd']
        log_means = cond['processed']['full_log_means']
        log_stds = cond['processed']['full_log_stds']

        plt.bar(
            [x + offset for x in rd],
            log_means,
            width=bar_width,
            color=color,
            alpha=0.6,
            label=cond_name,
        )

        plt.errorbar(
            [x + offset for x in rd],
            log_means,
            yerr=log_stds,
            fmt='o',
            color=color,
            capsize=3,
        )

    # Fitted curves + intersections
    for (cond_name, cond), color in zip(
        conditions_data.items(),
        colors.values(),
    ):
        if not cond['fit']['success']:
            continue

        fit = cond['fit']
        x_target, y_target = cond['intersection']

        plt.plot(
            fit['x_fit'],
            fit['log_y_fit'],
            color=color,
            label=(
                f'{cond_name} Fit: '
                f'y = {fit["A"]:.0f}e^(-{fit["k"]:.2f}x) '
                f'+ {control_data["control_mean"]:.2f}'
            ),
        )

        if y_target is not None:
            plt.plot(
                x_target,
                y_target,
                'o',
                color=color,
                label=(
                    f'{cond_name} Intersection '
                    f'({x_target:.1f}, {y_target:.2f})'
                ),
            )

    # Control band
    plt.axhspan(
        control_data['control_log_lower'],
        control_data['control_log_upper'],
        color='gray',
        alpha=0.2,
        label='Control Band (Mean ± 3 SD)',
    )

    plt.axhline(
        control_data['control_log_mean'],
        color='gray',
        linestyle='--',
        label=(
            f'Control Mean '
            f'(log10({control_data["control_mean"]:.2f}))'
        ),
    )

    plt.xlabel('Cycle Number (rd)')
    plt.ylabel('Signal Intensity (log10)')
    plt.title(
        'Optimized Decay Experiment: Multiple Conditions '
        '(Log10 Scale, Fixed C)'
    )

    plt.xlim(-1, 70)
    plt.ylim(1.5, 5)
    plt.legend(fontsize=8, ncol=2)
    plt.grid(True, ls='--')

    if output_file:
        save_plot(fig, output_file)

    plt.show()
    return fig


def main(config):
    """
    Main pipeline.
    """
    conditions = config['conditions']
    colors = config['colors']
    n_sd = config.get('n_sd', 3)
    exclude_cycles = config.get('exclude_cycles', {})
    output_file = config.get('output_file')

    # Pool control data
    control_all = []
    for cond in conditions.values():
        control_all.extend(cond['control'])

    conditions_data = {}

    for cond_name, cond in conditions.items():
        processed = process_data(
            cond['rd'],
            cond['data'],
            control_all,
            exclude_cycles.get(cond_name, []),
        )

        fit = fit_exp_decay(
            processed['filtered_rd'],
            processed['filtered_means'],
            processed['filtered_stds'],
            cond['initial_guess'],
            processed['control_mean'],
        )

        ttests = perform_ttests(
            cond['rd'],
            cond['data'],
            control_all,
        )

        x_target, y_target = find_intersection(
            fit['A'] if fit['success'] else 0,
            fit['k'] if fit['success'] else 0,
            processed['control_mean'],
            processed['control_std'],
            n_sd,
        )

        conditions_data[cond_name] = {
            'rd': cond['rd'],
            'processed': processed,
            'fit': fit,
            'ttests': ttests,
            'intersection': (x_target, y_target),
        }

    plot_conditions(
        conditions_data,
        colors,
        processed,
        output_file,
    )


if __name__ == '__main__':
    config = {
        'conditions': {
            'Condition 1': {
                'rd': [0, 1, 5, 9],
                'data': [
                    [27834, 6638, 4139, 2979],
                    [24117, 7041, 3980, 2938],
                    [26610, 7242, 3826, 2440],
                ],
                'control': [61.8, 57.9, 61.4],
                'initial_guess': [7000, 0.5],
            },
            'Condition 2': {
                'rd': [0, 1, 5, 9, 13],
                'data': [
                    [26610, 11196, 5866, 3957, 1965],
                    [25873, 10554, 5498, 3679, 2016],
                    [26165, 10734, 5468, 3861, 2079],
                ],
                'control': [61.8, 57.9, 61.4],
                'initial_guess': [10000, 0.3],
            },
            'Condition 3': {
                'rd': [0, 1, 5, 9, 13],
                'data': [
                    [24805, 10764, 4428, 2713, 1185],
                    [25583, 10734, 4645, 2243, 1165],
                    [25728, 10704, 4606, 2313, 1198],
                ],
                'control': [61.8, 57.9, 61.4],
                'initial_guess': [10000, 0.4],
            },
        },
        'colors': {
            'Condition 1': '#36A2EB',
            'Condition 2': '#FF6384',
            'Condition 3': '#4BC0C0',
        },
        'n_sd': 3,
        'exclude_cycles': {
            'Condition 1': [],
            'Condition 2': [],
            'Condition 3': [],
        },
        'output_file': 'optimized_decay_plot_included_0rd_600dpi-1.png',
    }

    main(config)
