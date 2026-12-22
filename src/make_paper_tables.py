#!/usr/bin/env python3
"""Generate every numerical table below from the delivered result CSVs."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'manuscript'


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / 'source_results/monitoring_false_alarms.csv')
    df = df[df.method == 'slope_ai']
    labels = {'gaussian': 'Gaussian', 'student5': 'Student $t_5$',
              'common_volatility': 'Common volatility',
              'asynchronous_volatility': 'Asynchronous volatility'}
    lines = [r'\begin{tabular}{lrrl}', r'\toprule',
             r'Null family & Gaussian cutoff & Matched cutoff & Matched 95\% interval \\',
             r'\midrule']
    for key, label in labels.items():
        g = df[(df.null_family == key) & (df.calibration == 'Gaussian')].iloc[0]
        m = df[(df.null_family == key) & (df.calibration == 'Matched family')].iloc[0]
        lines.append(f'{label} & {g.false_alarm_rate:.4f} & {m.false_alarm_rate:.4f} & '
                     f'$[{m.ci95_low:.4f},{m.ci95_high:.4f}]$ '+r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (OUT / 'table_calibration.tex').write_text('\n'.join(lines)+'\n')

    df = pd.read_csv(ROOT / 'source_results/empirical_comparisons.csv')
    df = df[(df.candidate == 'M2') & (df.reference == 'M1')]
    lines = [r'\begin{tabular}{llrll}', r'\toprule',
             r'Industries & Exposure & $\Delta$QLIKE & Paired 95\% interval & Status \\',
             r'\midrule']
    for panel, exposure in [('industry12','gmv'),('industry12','equal_weight'),
                            ('industry49','gmv'),('industry49','equal_weight')]:
        r = df[(df.universe == panel) & (df.portfolio == exposure)].iloc[0]
        status = 'Primary' if panel == 'industry12' and exposure == 'gmv' else 'Secondary'
        name = 'Capped GMV' if exposure == 'gmv' else 'Equal weight'
        lines.append(f'{panel.replace("industry", "")} & {name} & {r.mean_loss_difference:+.6f} & '
                     f'$[{r.ci95_low:+.6f},{r.ci95_high:+.6f}]$ & {status} '+r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (OUT / 'table_finance.tex').write_text('\n'.join(lines)+'\n')
    print('Generated calibration and financial tables from archived numerical results.')


if __name__ == '__main__':
    main()
