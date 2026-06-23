# Panel-GMM-model-code

import pandas as pd

df = pd.read_excel("panel data top 9.xlsx")

df = df.sort_values(['bank_id', 'date'])
df = df.set_index(['bank_id', 'date'])

df.head()

pip install pydynpd

import numpy as np
from pydynpd import regression

g = df.groupby(level=0)

df['Y_lag1']  = g['Y'].shift(1)
df['brlag'] = g['baserate'].shift(2)

df['NIM_2']  = g['NIM'].shift(2)

df['CRED_GR_2'] = g['CRED_GR'].shift(2)

df['BaseRate'] = g['BASERATE'].shift(2)
df['D_BASERATE_2'] = df.groupby(level=0)['BaseRate'].diff(1)

df['LEV_RATIO']  = g['LEVRATIO'].shift(3)
df['D_CAPRATIO_3'] = df.groupby(level=0)['LEV_RATIO'].diff(1)



df_gmm = df.reset_index()
df_gmm = df_gmm.rename(columns={'bank_id': 'entity'})
df_gmm['time_int'] = df_gmm.groupby('entity').cumcount()


cols_needed = ['entity', 'time_int', 'Y', 'CRED_GR_2', 'D_CAPRATIO_3', 'D_BASERATE_2', 'NIM_2']
df_model = df_gmm[cols_needed].dropna().copy()

print(f"Данные готовы. Банков: {df_model['entity'].nunique()}, Наблюдений: {len(df_model)}")


print("\n" + "="*60)
print("РЕЗУЛЬТАТЫ СИСТЕМНОГО GMM")
print("="*60)

try:
    command_final = (
    'Y L1.Y CRED_GR_2 D_BASERATE_2 D_CAPRATIO_3 NIM_2  | '
    'gmm(Y, 2:3) iv(D_BASERATE_2 D_CAPRATIO_3 CRED_GR_2 NIM_2  ) | '
    'collapse '
)

    model_result = regression.abond(command_final, df_model, ['entity', 'time_int'])

    
except Exception as e:
    print(f"Ошибка: {e}")


    
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats


bank_names = {
    1: 'Халык', 2: 'Каспи', 3: 'БЦК', 4: 'Форте',
    5: 'Евразийский', 6: 'РБК', 7: 'Береке', 8: 'Нурбанк', 9: 'ВТБ'
}

colors = {
    1: '#1f77b4', 2: '#e377c2', 3: '#2ca02c', 4: '#ffd700',
    5: '#9467bd', 6: '#d62728', 7: '#98df8a', 8: '#8c564b', 9: '#17becf'
}

variables = {
    'CRED_GR':   'Δln(кредиты), годовой темп прироста',
    'BASERATE':    'Δ базовая ставка, п.п.',
    'LEVRATIO': 'Δ коэффициент капитализации',
    'NIM':    'NIM, %',
}


def plot_all_variables(df, save=True):
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()

    beta_info = {
        'CRED_GR':   ('β < 0 (отриц. связь)', '#d62728'),
        'BASERATE':    ('β < 0 (отриц. связь)', '#d62728'),
        'LEVRATIO': ('β > 0 (полож. связь)', '#2ca02c'),
        'NIM':    ('β < 0 (отриц. связь)', '#d62728'),
    }

    for idx, (var, xlabel) in enumerate(variables.items()):
        ax = axes[idx]

        for bank_id, group in df.groupby('bank_id'):
            ax.scatter(group[var], group['Y'],
                       color=colors[bank_id], alpha=0.7, s=40, zorder=3)

        
        x = df[var].values
        y = df['Y'].values
        mask = np.isfinite(x) & np.isfinite(y)

        
        if var == 'NIM':
            mask = mask & (x >= 0) & (x <= 12)
        slope, intercept, *_ = stats.linregress(x[mask], y[mask])
        x_line = np.linspace(np.percentile(x[mask], 2), np.percentile(x[mask], 98), 100)
        ax.plot(x_line, slope * x_line + intercept, 'k--', linewidth=1.5, zorder=4)

        
        beta_label, beta_color = beta_info[var]
        ax.text(0.97, 0.05, beta_label, transform=ax.transAxes,
                ha='right', va='bottom', fontsize=10,
                color=beta_color, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          edgecolor=beta_color, linewidth=1.5))

        
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('ln(1 + ND/D)', fontsize=11)

        
        if var == 'NIM':
            ax.set_xlim(left=0, right=12)

        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    
    handles = [mpatches.Patch(color=colors[i], label=bank_names[i]) for i in range(1, 10)]
    handles.append(plt.Line2D([0], [0], color='black', linestyle='--', label='Линия тренда'))
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(1.13, 0.98),
               fontsize=9, frameon=True, title='Банк')

    plt.suptitle('Зависимость структуры фондирования от факторов\n(системный GMM, 9 банков Казахстана)',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()

    if save:
        plt.savefig('scatter_all_variables.png', dpi=150, bbox_inches='tight', facecolor='white')
        print("Сохранено: scatter_all_variables.png")
    plt.show()

plot_all_variables(df, save=True)
