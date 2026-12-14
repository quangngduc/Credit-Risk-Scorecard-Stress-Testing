"""
Module: Scorecard.py
Description: Auditable, leakage-free Behavioral Credit Scorecard pipeline:
  - Step 1: Data Audit (duplicate IDs vs feature-profile overlaps, zero-bill/payment reconciliation)
  - Step 2: Domain-Aligned Binning & WoE/IV (fit strictly on Training set)
  - Step 3: VIF/Sign/Significance Pruned MLE Logit + Benchmark Comparison + Inside-Fold Leakage-Free CV
  - Step 4: Discrimination, Decile Calibration (with Wilson 95% CIs & H-L test), & Fixed-Model Bootstrap
  - Step 5: EAD-Normalized Weighted-Bootstrap Portfolio-Mix Sensitivity + Illustrative Vasicek/ASRF Tail Risk
  - Step 6: Candidate Behavioral Threshold Analysis & Reproducibility Exports
"""

import os
import sys
import zipfile
import warnings
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.utils import resample
from scipy.stats import ks_2samp, norm, chi2

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI']
plt.rcParams['axes.unicode_minus'] = False


# ==============================================================================
# SCORECARD ENGINE (ENTROPY BINNING, DOMAIN OVERRIDES, WOE/IV, SIDDIQI SCALING)
# ==============================================================================
class ScorecardPyCompat:
    @staticmethod
    def _get_tree_breaks(x_clean: pd.Series, y_clean: pd.Series, max_leaf_nodes: int = 5, min_perc: float = 0.05):
        unique_vals = np.sort(x_clean.unique())
        if len(unique_vals) <= max_leaf_nodes:
            return [float(v) for v in unique_vals[:-1]]
        min_samples_leaf = max(int(len(x_clean) * min_perc), 1)
        clf = DecisionTreeClassifier(
            criterion='entropy',
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            random_state=42
        )
        clf.fit(x_clean.values.reshape(-1, 1), y_clean.values)
        thresholds = clf.tree_.threshold[clf.tree_.threshold != -2]
        return sorted(list(set(float(np.round(t, 6)) for t in thresholds)))

    @staticmethod
    def build_bin_table(dt: pd.DataFrame, col: str, y: str, edges: list, labels: list = None, right: bool = False) -> pd.DataFrame:
        y_series = dt[y].astype(int)
        x_series = pd.to_numeric(dt[col], errors='coerce')
        total_good = max((y_series == 0).sum(), 1)
        total_bad = max((y_series == 1).sum(), 1)
        total_count = len(dt)

        if labels is None:
            labels = []
            for i in range(len(edges) - 1):
                low_str = "-inf" if np.isneginf(edges[i]) else f"{edges[i]:g}"
                high_str = "inf" if np.isposinf(edges[i + 1]) else f"{edges[i + 1]:g}"
                if right:
                    labels.append(f"({low_str},{high_str}]" if not np.isposinf(edges[i + 1]) else f"({low_str},inf)")
                else:
                    labels.append(f"[{low_str},{high_str})")

        binned = pd.cut(x_series, bins=edges, labels=labels, right=right)
        rows = []
        for idx, label in enumerate(labels):
            mask = (binned == label)
            cnt = int(mask.sum())
            bad = int((y_series[mask] == 1).sum())
            good = cnt - bad
            badprob = bad / cnt if cnt > 0 else 0.0
            dist_good = (good if good > 0 else 0.5) / total_good
            dist_bad = (bad if bad > 0 else 0.5) / total_bad
            woe = float(np.log(dist_bad / dist_good))
            bin_iv = float((dist_bad - dist_good) * woe)
            brk_val = edges[idx + 1]
            rows.append({
                'variable': col, 'bin': label, 'count': cnt,
                'count_distr': cnt / total_count if total_count > 0 else 0.0,
                'good': good, 'bad': bad, 'badprob': badprob,
                'woe': woe, 'bin_iv': bin_iv,
                'breaks': "inf" if np.isposinf(brk_val) else str(brk_val),
                '_low': edges[idx], '_high': edges[idx + 1], '_right': right
            })
        bin_df = pd.DataFrame(rows)
        bin_df['total_iv'] = bin_df['bin_iv'].sum()
        return bin_df

    @staticmethod
    def woebin(dt: pd.DataFrame, y: str = 'target', custom_bins: dict = None) -> dict:
        features = [c for c in dt.columns if c != y]
        y_series = dt[y].astype(int)
        custom_bins = custom_bins or {}
        bins_dict = {}
        for col in features:
            if col in custom_bins:
                cfg = custom_bins[col]
                bins_dict[col] = ScorecardPyCompat.build_bin_table(
                    dt, col, y, edges=cfg['edges'], labels=cfg.get('labels'), right=cfg.get('right', False)
                )
            else:
                x_series = pd.to_numeric(dt[col], errors='coerce')
                valid_mask = x_series.notna()
                breaks = ScorecardPyCompat._get_tree_breaks(x_series[valid_mask], y_series[valid_mask])
                edges = [-np.inf] + breaks + [np.inf]
                bins_dict[col] = ScorecardPyCompat.build_bin_table(dt, col, y, edges=edges, right=False)
        return bins_dict

    @staticmethod
    def iv_from_bins(bins: dict) -> pd.DataFrame:
        rows = [{'variable': v, 'info_value': float(bdf['total_iv'].iloc[0])} for v, bdf in bins.items()]
        return pd.DataFrame(rows).sort_values(by='info_value', ascending=False).reset_index(drop=True)

    @staticmethod
    def woebin_ply(dt: pd.DataFrame, bins: dict) -> pd.DataFrame:
        out = pd.DataFrame(index=dt.index)
        for col in dt.columns:
            if col in bins:
                bin_df = bins[col]
                edges = list(bin_df['_low'].values) + [bin_df['_high'].iloc[-1]]
                right = bool(bin_df['_right'].iloc[0]) if '_right' in bin_df.columns else False
                woe_vals = bin_df['woe'].values
                x_series = pd.to_numeric(dt[col], errors='coerce').values
                side = 'left' if right else 'right'
                idx = np.searchsorted(edges[1:-1], x_series, side=side)
                out[f"{col}_woe"] = woe_vals[idx]
            else:
                out[col] = dt[col].values
        return out

    @staticmethod
    def scorecard(bins: dict, intercept: float, coef_map: dict, points0: float = 600, odds0: float = 1/19, pdo: float = 20) -> dict:
        B = pdo / np.log(2)
        A = points0 + B * np.log(odds0)
        basepoints = float(np.round(A - B * intercept))
        card = {
            'basepoints': pd.DataFrame({
                'variable': ['basepoints'], 'bin': ['All Existing Accounts'],
                'woe': [np.nan], 'points': [basepoints]
            })
        }
        for xcol, coef in coef_map.items():
            var_name = xcol[:-4] if xcol.endswith('_woe') else xcol
            if var_name in bins:
                bin_df = bins[var_name].copy()
                bin_df['points'] = np.round(-B * float(coef) * bin_df['woe'])
                card[var_name] = bin_df
        return card

    @staticmethod
    def scorecard_ply(dt: pd.DataFrame, card: dict) -> pd.DataFrame:
        basepoints = float(card['basepoints']['points'].iloc[0])
        total_score = np.full(len(dt), basepoints, dtype=float)
        for var_name, bin_df in card.items():
            if var_name == 'basepoints' or var_name not in dt.columns:
                continue
            edges = list(bin_df['_low'].values) + [bin_df['_high'].iloc[-1]]
            right = bool(bin_df['_right'].iloc[0]) if '_right' in bin_df.columns else False
            pts_vals = bin_df['points'].values
            x_series = pd.to_numeric(dt[var_name], errors='coerce').values
            side = 'left' if right else 'right'
            idx = np.searchsorted(edges[1:-1], x_series, side=side)
            total_score += pts_vals[idx]
        return pd.DataFrame({'score': total_score}, index=dt.index)


sc = ScorecardPyCompat()

CUSTOM_BINS = {
    'PAY_1': {
        'edges': [-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf],
        'labels': ['No Consumption (-2)', 'Paid in Full (-1)', 'Revolving (0)', '1-Month Delay (1)', '2+ Months Delay (>=2)'],
        'right': False,
    },
    'MAX_DLQ': {
        'edges': [-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf],
        'labels': ['No Consumption (-2)', 'Paid in Full (-1)', 'Revolving (0)', '1-Month Max (1)', '2+ Months Max (>=2)'],
        'right': False,
    },
    'UTIL_RATIO': {
        'edges': [-np.inf, 0.0, 0.30, 0.80, 1.00, np.inf],
        'labels': ['<= 0%\n(Zero/Credit)', '(0%, 30%]\n(Low)', '(30%, 80%]\n(Moderate-High)', '(80%, 100%]\n(Near-Limit)', '> 100%\n(Over-Limit)'],
        'right': True,
    },
}
PROTECTED_DEMO = {'SEX', 'MARRIAGE', 'EDUCATION', 'AGE'}


def save_dataframes_to_xlsx(sheets_dict: dict, file_path: str):
    """Export multiple DataFrames to a standard OpenXML .xlsx workbook."""
    try:
        with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
            for sheet_name, df in sheets_dict.items():
                df.to_excel(writer, sheet_name=sheet_name, index=False)
        return
    except Exception:
        pass

    def _col_letter(n: int) -> str:
        s = ""
        while n >= 0:
            s = chr(n % 26 + 65) + s
            n = n // 26 - 1
        return s

    with zipfile.ZipFile(file_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        sheet_names = list(sheets_dict.keys())
        override_sheets = "".join(
            f'<Override PartName="/xl/worksheets/sheet{i+1}.xml" '
            f'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(len(sheet_names))
        )
        zf.writestr('[Content_Types].xml',
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                    '<Default Extension="xml" ContentType="application/xml"/>'
                    '<Override PartName="/xl/workbook.xml" '
                    'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                    f'{override_sheets}</Types>')
        zf.writestr('_rels/.rels',
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
                    'Target="xl/workbook.xml"/></Relationships>')
        sheets_xml = "".join(f'<sheet name="{escape(name[:31])}" sheetId="{i+1}" r:id="rId{i+1}"/>' for i, name in enumerate(sheet_names))
        zf.writestr('xl/workbook.xml',
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                    f'<sheets>{sheets_xml}</sheets></workbook>')
        wb_rels = "".join(
            f'<Relationship Id="rId{i+1}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i+1}.xml"/>'
            for i in range(len(sheet_names))
        )
        zf.writestr('xl/_rels/workbook.xml.rels',
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    f'{wb_rels}</Relationships>')
        for idx, (_, df) in enumerate(sheets_dict.items()):
            rows_xml = []
            cols = list(df.columns)
            header_cells = [f'<c r="{_col_letter(c_idx)}1" t="inlineStr"><is><t>{escape(str(col_name))}</t></is></c>' for c_idx, col_name in enumerate(cols)]
            rows_xml.append(f'<row r="1">{"".join(header_cells)}</row>')
            for r_idx, row in enumerate(df.itertuples(index=False), start=2):
                cells = []
                for c_idx, val in enumerate(row):
                    ref = f"{_col_letter(c_idx)}{r_idx}"
                    if pd.isna(val):
                        continue
                    elif isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
                        cells.append(f'<c r="{ref}"><v>{val}</v></c>')
                    else:
                        cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(val))}</t></is></c>')
                rows_xml.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
            zf.writestr(f'xl/worksheets/sheet{idx+1}.xml',
                        '<?xml version="1.0" encoding="UTF-8"?>'
                        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                        f'<sheetData>{"".join(rows_xml)}</sheetData></worksheet>')


def _fit_pruned_woe_logit(train_df: pd.DataFrame, custom_bins: dict = None):
    """Fit binning, IV screen, VIF/sign/significance pruning, and MLE Logit strictly on train_df."""
    bins = sc.woebin(train_df, y='target', custom_bins=custom_bins or CUSTOM_BINS)
    iv_df = sc.iv_from_bins(bins)
    cand_vars = [v for v in iv_df[iv_df['info_value'] >= 0.02]['variable'].tolist() if v not in PROTECTED_DEMO]
    cand_bins = {k: bins[k] for k in cand_vars}
    train_woe = sc.woebin_ply(train_df[cand_vars + ['target']], cand_bins)
    y_train = train_df['target'].values
    cols = [c for c in train_woe.columns if c != 'target']
    pruned_log = []

    while True:
        X_cur = train_woe[cols]
        vifs = pd.Series([variance_inflation_factor(X_cur.values, i) for i in range(len(cols))], index=cols)
        if vifs.max() >= 5.0:
            drop_c = vifs.idxmax()
            pruned_log.append((drop_c, f"VIF={vifs[drop_c]:.2f}"))
            cols.remove(drop_c)
            continue
        m_tmp = sm.Logit(y_train, sm.add_constant(X_cur)).fit(disp=False)
        coefs, pvals = m_tmp.params[1:], m_tmp.pvalues[1:]
        if (coefs <= 0).any():
            drop_c = coefs.idxmin()
            pruned_log.append((drop_c, f"Negative coef={coefs[drop_c]:.4f}, p={pvals[drop_c]:.4f}"))
            cols.remove(drop_c)
            continue
        if (pvals >= 0.05).any():
            drop_c = pvals.idxmax()
            pruned_log.append((drop_c, f"Insignificant p={pvals[drop_c]:.4f}, coef={coefs[drop_c]:.4f}"))
            cols.remove(drop_c)
            continue
        break

    logit_res = sm.Logit(y_train, sm.add_constant(train_woe[cols])).fit(disp=False)
    return bins, iv_df, cand_vars, train_woe, cols, logit_res, pruned_log


# ==============================================================================
# STEP 1: DATA AUDIT (OPTION A PRIMARY N=30,000 + OPTION B DEDUP SENSITIVITY)
# ==============================================================================
def step1_load_audit_and_clean(data_path: str, test_size: float = 0.3, random_state: int = 42, drop_feature_dups: bool = False):
    print("=" * 80)
    print("STEP 1: DATA QUALITY AUDIT, FEATURE ENGINEERING & STRATIFIED SPLIT")
    print("=" * 80)

    raw = pd.read_excel(data_path, header=1)
    raw = raw.rename(columns={'default payment next month': 'target', 'PAY_0': 'PAY_1'})
    bill_cols = [f'BILL_AMT{i}' for i in range(1, 7)]
    pay_amt_cols = [f'PAY_AMT{i}' for i in range(1, 7)]
    pay_cols = [f'PAY_{i}' for i in range(1, 7)]
    feat_cols = [c for c in raw.columns if c not in ('ID', 'target')]

    dup_id_count = int(raw['ID'].duplicated().sum())
    missing_total = int(raw.isna().sum().sum())
    raw_noid = raw.drop(columns=['ID']).reset_index(drop=True)
    dup_feat_target = int(raw_noid.duplicated().sum())
    dup_feat_only = int(raw[feat_cols].duplicated().sum())
    dup_rows = raw_noid.loc[raw_noid.duplicated(keep='first')]
    dormant_in_dups = int((dup_rows[bill_cols].eq(0).all(axis=1) & dup_rows[pay_amt_cols].eq(0).all(axis=1)).sum())

    dedup_noid = raw_noid.drop_duplicates().reset_index(drop=True)

    def _zero_stats(d):
        m6 = d[bill_cols].eq(0).all(axis=1) & d[pay_amt_cols].eq(0).all(axis=1)
        mb = d['BILL_AMT1'] <= 0
        mz = d['BILL_AMT1'] == 0
        mn = d['BILL_AMT1'] < 0
        return {
            'N': len(d), 'defaults': int(d['target'].sum()), 'bad_rate': float(d['target'].mean()),
            'all6_zero_n': int(m6.sum()), 'all6_zero_def': int(d.loc[m6, 'target'].sum()), 'all6_zero_br': float(d.loc[m6, 'target'].mean()),
            'bill1_le0_n': int(mb.sum()), 'bill1_le0_def': int(d.loc[mb, 'target'].sum()), 'bill1_le0_br': float(d.loc[mb, 'target'].mean()),
            'bill1_eq0_n': int(mz.sum()), 'bill1_eq0_def': int(d.loc[mz, 'target'].sum()), 'bill1_eq0_br': float(d.loc[mz, 'target'].mean()),
            'bill1_lt0_n': int(mn.sum()), 'bill1_lt0_def': int(d.loc[mn, 'target'].sum()), 'bill1_lt0_br': float(d.loc[mn, 'target'].mean()),
        }

    pay1_m2 = raw_noid['PAY_1'] == -2
    audit = {
        'raw_n': len(raw),
        'missing_total': missing_total,
        'dup_id_count': dup_id_count,
        'dup_feat_target': dup_feat_target,
        'dup_feat_only': dup_feat_only,
        'dormant_in_dups': dormant_in_dups,
        'raw_zero_stats': _zero_stats(raw_noid),
        'dedup_zero_stats': _zero_stats(dedup_noid),
        'pay_eq_1_counts': {c: int((raw_noid[c] == 1).sum()) for c in pay_cols},
        'pay1_m2_n': int(pay1_m2.sum()),
        'pay1_m2_pos_bill_n': int((pay1_m2 & (raw_noid['BILL_AMT1'] > 0)).sum()),
        'pay1_m2_pos_bill_pct': float((pay1_m2 & (raw_noid['BILL_AMT1'] > 0)).sum() / pay1_m2.sum()),
        'abrupt_jump_n': int(((raw_noid['PAY_2'] <= 0) & (raw_noid['PAY_1'] >= 2)).sum()),
        'already_dlq_2plus_n': int((raw_noid['PAY_1'] >= 2).sum()),
        'over_limit_n': int(((raw_noid['BILL_AMT1'] / raw_noid['LIMIT_BAL']) > 1.0).sum()),
        'over_limit_pct': float(((raw_noid['BILL_AMT1'] / raw_noid['LIMIT_BAL']) > 1.0).mean()),
        'max_util_ratio': float((raw_noid['BILL_AMT1'] / raw_noid['LIMIT_BAL']).max()),
    }

    # Primary dataset: Option A retains all 30,000 unique-ID accounts (0 duplicate IDs; 30/35 identical-profile rows are 6M zero-activity accounts)
    df = dedup_noid.copy() if drop_feature_dups else raw_noid.copy()
    df['EDUCATION'] = df['EDUCATION'].replace([0, 5, 6], 4)
    df['MARRIAGE'] = df['MARRIAGE'].replace([0], 3)
    df['UTIL_RATIO'] = df['BILL_AMT1'] / df['LIMIT_BAL']
    df['MAX_DLQ'] = df[pay_cols].max(axis=1)

    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df['target'])
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(f"- Raw rows: {audit['raw_n']:,} | Missing values: {missing_total} | Duplicate IDs: {dup_id_count}")
    print(f"- Identical feature+target rows (excl. ID): {dup_feat_target} ({dormant_in_dups} are 6M zero-bill/payment accounts)")
    print(f"- Identical feature-only rows (excl. ID & target): {dup_feat_only}")
    print(f"- Primary Specification: {'Option B (Dedup)' if drop_feature_dups else 'Option A (Full unique-ID sample)'}, N={len(df):,} (Default rate: {df['target'].mean()*100:.2f}%)")
    print(f"- Train: {len(train_df):,} ({train_df['target'].mean()*100:.2f}% bad) | Test: {len(test_df):,} ({test_df['target'].mean()*100:.2f}% bad)")
    return df, train_df, test_df, audit


# ==============================================================================
# STEP 2: DOMAIN-ALIGNED BINNING, WOE, IV & EDA FIGURES (FIT ONLY ON TRAIN)
# ==============================================================================
def step2_binning_and_woe(df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str, fig_dir: str):
    print("\n" + "=" * 80)
    print("STEP 2: DOMAIN-ALIGNED BINNING, WOE & IV (FIT STRICTLY ON TRAINING SET)")
    print("=" * 80)

    bins, iv_df, candidate_vars, train_woe_cand, final_cols, logit_res, pruned_log = _fit_pruned_woe_logit(train_df)
    iv_df.to_csv(os.path.join(output_dir, 'iv_summary.csv'), index=False)
    candidate_bins = {k: bins[k] for k in candidate_vars}
    test_woe_cand = sc.woebin_ply(test_df[candidate_vars + ['target']], candidate_bins)

    print("\n[Information Value (IV) Ranking — Training Set (n = {:,})]:".format(len(train_df)))
    print(iv_df.to_string(index=False))

    # --- FIGURE 1: EDA (LIMIT_BAL) + WoE Multicollinearity Heatmap ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    lim_edges = [0, 50000, 100000, 200000, 300000, 2000000]
    lim_labels = ['<=50k', '50k-100k', '100k-200k', '200k-300k', '>300k']
    lim_grp = pd.cut(df['LIMIT_BAL'], bins=lim_edges, labels=lim_labels)
    lim_stats = df.groupby(lim_grp, observed=False)['target'].agg(['count', 'mean']).reset_index()

    ax1 = axes[0]
    ax1_t = ax1.twinx()
    ax1.bar(lim_stats['LIMIT_BAL'].astype(str), lim_stats['count'], color='#3498db', alpha=0.65, edgecolor='#2c3e50', label='Account Count')
    ax1_t.plot(lim_stats['LIMIT_BAL'].astype(str), lim_stats['mean'] * 100, color='#c0392b', marker='o', linewidth=2.4, label='Default Rate (%)')
    for i, r in lim_stats.iterrows():
        ax1_t.text(i, r['mean'] * 100 + 1.3, f"{r['mean']*100:.1f}%", ha='center', color='#c0392b', fontweight='bold', fontsize=9)
    ax1.set_title(f'A. Default Rate by Credit Limit Tier (N = {len(df):,})', fontsize=11.5, fontweight='bold')
    ax1.set_xlabel('Credit Limit (NT$)')
    ax1.set_ylabel('Number of Accounts')
    ax1_t.set_ylabel('Default Rate (%)', color='#c0392b')
    ax1_t.set_ylim(0, 40)
    ax1.grid(axis='y', linestyle='--', alpha=0.4)

    corr_vars = [c for c in ['PAY_1_woe', 'MAX_DLQ_woe', 'PAY_2_woe', 'PAY_3_woe', 'PAY_4_woe', 'PAY_5_woe', 'PAY_6_woe',
                             'BILL_AMT5_woe', 'BILL_AMT6_woe', 'UTIL_RATIO_woe', 'LIMIT_BAL_woe'] if c in train_woe_cand.columns]
    corr_mat = train_woe_cand[corr_vars].corr()
    short_names = [c.replace('_woe', '') for c in corr_vars]
    sns.heatmap(corr_mat, annot=True, fmt='.2f', cmap='RdBu_r', center=0, vmin=-0.4, vmax=1.0,
                xticklabels=short_names, yticklabels=short_names, ax=axes[1],
                annot_kws={'size': 7.5}, cbar_kws={'shrink': 0.85})
    axes[1].set_title('B. WoE Correlation Matrix (Training Set Candidates)', fontsize=11.5, fontweight='bold')
    axes[1].tick_params(axis='x', rotation=45, labelsize=8.5)
    axes[1].tick_params(axis='y', rotation=0, labelsize=8.5)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'fig1_eda_multicollinearity.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)

    # --- FIGURE 2: Information Value Ranking ---
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    iv_sorted = iv_df.sort_values(by='info_value', ascending=True)
    bar_colors = [
        '#27ae60' if (row['info_value'] >= 0.02 and row['variable'] not in PROTECTED_DEMO)
        else ('#f39c12' if row['variable'] in PROTECTED_DEMO and row['info_value'] >= 0.02 else '#95a5a6')
        for _, row in iv_sorted.iterrows()
    ]
    bars = ax.barh(iv_sorted['variable'], iv_sorted['info_value'], color=bar_colors, edgecolor='#2c3e50', alpha=0.88)
    for bar, val in zip(bars, iv_sorted['info_value']):
        ax.text(val + 0.012, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va='center', fontsize=8.5, fontweight='bold')
    ax.axvline(0.02, color='#e74c3c', linestyle='--', linewidth=1.5, label='Selection Threshold (IV = 0.02)')
    ax.axvline(0.10, color='#f39c12', linestyle=':', linewidth=1.5, label='Medium Power (IV = 0.10)')
    ax.axvline(0.30, color='#8e44ad', linestyle='-.', linewidth=1.5, label='Strong Power (IV = 0.30)')
    ax.set_xlim(0, iv_sorted['info_value'].max() * 1.15)
    ax.set_xlabel('Information Value (IV)', fontsize=11)
    ax.set_title(f'Feature Predictive Power Ranking via Information Value (Training Set, n = {len(train_df):,})', fontsize=12.5, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9.5)
    ax.grid(axis='x', linestyle='--', alpha=0.45)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'fig2_iv_ranking.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)

    # --- FIGURE 3a & 3b: WoE Profiles for PAY_1 and UTIL_RATIO ---
    def _plot_woe_en(bin_df: pd.DataFrame, title: str, out_file: str):
        fig, ax1 = plt.subplots(figsize=(9.0, 4.8))
        x_pos = np.arange(len(bin_df))
        good_pct = bin_df['good'] / bin_df['count'].sum() * 100
        bad_pct = bin_df['bad'] / bin_df['count'].sum() * 100

        ax1.bar(x_pos, good_pct, color='#3498db', alpha=0.82, edgecolor='#2c3e50', label='Non-Default Share (%)')
        ax1.bar(x_pos, bad_pct, bottom=good_pct, color='#e74c3c', alpha=0.85, edgecolor='#2c3e50', label='Default Share (%)')
        for i, r in bin_df.iterrows():
            pct = r['count_distr'] * 100
            ax1.text(i, pct + 1.0, f"{pct:.1f}%\n(n={int(r['count']):,})", ha='center', va='bottom', fontsize=8.5)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(bin_df['bin'], fontsize=9)
        ax1.set_ylabel('Portfolio Share (%)', fontsize=10)
        ax1.set_ylim(0, max((good_pct + bad_pct).max() * 1.28, 18))
        ax1.legend(loc='upper left', fontsize=9)
        ax1.grid(axis='y', linestyle='--', alpha=0.4)

        ax2 = ax1.twinx()
        ax2.plot(x_pos, bin_df['badprob'] * 100, color='#c0392b', marker='o', linewidth=2.4, label='Observed Bad Rate (%)')
        y2_max = max(bin_df['badprob'].max() * 100 * 1.32, 25)
        for i, r in bin_df.iterrows():
            y_bar_equiv = (r['count_distr'] * 100) / ax1.get_ylim()[1] * y2_max
            y_bad = r['badprob'] * 100
            offset = 10.5 if abs(y_bad - y_bar_equiv) < 8 else 2.6
            ax2.text(i, y_bad + offset, f"{y_bad:.1f}%\n(WoE={r['woe']:+.2f})",
                     color='#922b21', ha='center', va='bottom', fontweight='bold', fontsize=8.3,
                     bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='none', alpha=0.85))
        ax2.set_ylabel('Default Rate (%)', color='#c0392b', fontsize=10)
        ax2.set_ylim(0, y2_max)
        ax2.legend(loc='upper right', fontsize=9)
        plt.title(title, fontsize=12, fontweight='bold')
        plt.tight_layout()
        fig.savefig(out_file, dpi=180, bbox_inches='tight')
        plt.close(fig)

    _plot_woe_en(bins['PAY_1'], f"WoE Binning Profile: Most Recent Repayment Status — PAY_1 (IV = {bins['PAY_1']['total_iv'].iloc[0]:.4f})",
                 os.path.join(fig_dir, 'fig3a_woe_pay1.png'))
    _plot_woe_en(bins['UTIL_RATIO'], f"Domain-Aligned WoE Profile: Credit Utilization Ratio — UTIL_RATIO (IV = {bins['UTIL_RATIO']['total_iv'].iloc[0]:.4f})",
                 os.path.join(fig_dir, 'fig3b_woe_util_ratio.png'))

    return bins, iv_df, candidate_vars, train_woe_cand, test_woe_cand, final_cols, logit_res, pruned_log


# ==============================================================================
# STEP 3: SCORECARD ESTIMATION, LEAKAGE-FREE INSIDE-FOLD CV & BENCHMARK MODELS
# ==============================================================================
def step3_scorecard_cv_and_benchmarks(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_woe_cand: pd.DataFrame,
    test_woe_cand: pd.DataFrame,
    bins: dict,
    final_cols: list,
    logit_res,
    pruned_log: list,
    output_dir: str,
    fig_dir: str
):
    print("\n" + "=" * 80)
    print("STEP 3: SCORECARD ESTIMATION, LEAKAGE-FREE CV & BENCHMARK COMPARISON")
    print("=" * 80)

    y_train = train_df['target'].values
    y_test = test_df['target'].values

    print("- Backward pruning trace (fit strictly on Training set):")
    for c_name, reason in pruned_log:
        print(f"    Dropped {c_name}: {reason}")

    # Full Econometric Estimation Table
    vifs_final = {col: float(variance_inflation_factor(train_woe_cand[final_cols].values, i)) for i, col in enumerate(final_cols)}
    est_rows = [{
        'Feature': 'Intercept (const)', 'Coef': float(logit_res.params['const']),
        'Std_Err': float(logit_res.bse['const']), 'Wald_z': float(logit_res.tvalues['const']),
        'p_value': float(logit_res.pvalues['const']), 'VIF': np.nan
    }]
    for col in final_cols:
        est_rows.append({
            'Feature': col, 'Coef': float(logit_res.params[col]),
            'Std_Err': float(logit_res.bse[col]), 'Wald_z': float(logit_res.tvalues[col]),
            'p_value': float(logit_res.pvalues[col]), 'VIF': vifs_final[col]
        })
    est_df = pd.DataFrame(est_rows)
    est_df.to_csv(os.path.join(output_dir, 'model_estimation_table.csv'), index=False)
    print(f"\n[Final Pruned Econometric Model ({len(final_cols)} Predictors, McFadden Pseudo-R2 = {logit_res.prsquared:.4f})]:")
    print(est_df.to_string(index=False))

    # Strict Inside-Fold 5-Fold Cross-Validation (refitting binning, WoE, IV screen, pruning, and MLE inside every fold!)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs, cv_briers = [], []
    for tr_idx, va_idx in skf.split(train_df, y_train):
        ftr, fva = train_df.iloc[tr_idx].reset_index(drop=True), train_df.iloc[va_idx].reset_index(drop=True)
        fbins, _, fcands, _, fcols, fm_fin, _ = _fit_pruned_woe_logit(ftr)
        fva_w = sc.woebin_ply(fva[fcands + ['target']], {k: fbins[k] for k in fcands})
        fp = fm_fin.predict(sm.add_constant(fva_w[fcols])).values
        cv_aucs.append(roc_auc_score(fva['target'].values, fp))
        cv_briers.append(brier_score_loss(fva['target'].values, fp))
    cv_summary = {
        'cv_auc_mean': float(np.mean(cv_aucs)), 'cv_auc_sd': float(np.std(cv_aucs)),
        'cv_brier_mean': float(np.mean(cv_briers)), 'cv_brier_sd': float(np.std(cv_briers)),
    }
    print(f"\n- Leakage-Free Inside-Fold 5-Fold CV (all preprocessing refit inside each fold):")
    print(f"    Mean CV AUC = {cv_summary['cv_auc_mean']:.4f} +/- {cv_summary['cv_auc_sd']:.4f} | Mean CV Brier = {cv_summary['cv_brier_mean']:.4f}")

    # Predictions for primary WoE Scorecard
    train_pd = logit_res.predict(sm.add_constant(train_woe_cand[final_cols])).values
    test_pd = logit_res.predict(sm.add_constant(test_woe_cand[final_cols])).values

    # Benchmark Model Comparison on Identical Holdout Test Set
    tr_p1 = sc.woebin_ply(train_df[['PAY_1', 'target']], {'PAY_1': bins['PAY_1']})
    te_p1 = sc.woebin_ply(test_df[['PAY_1', 'target']], {'PAY_1': bins['PAY_1']})
    m_p1 = sm.Logit(y_train, sm.add_constant(tr_p1[['PAY_1_woe']])).fit(disp=False)
    pred_p1 = m_p1.predict(sm.add_constant(te_p1[['PAY_1_woe']])).values

    raw_beh_cols = [c for c in train_df.columns if c not in ('target', 'SEX', 'MARRIAGE', 'EDUCATION', 'AGE')]
    pipe_lr = Pipeline([('sc', StandardScaler()), ('lr', LogisticRegression(C=1.0, max_iter=1000, random_state=42))])
    pipe_lr.fit(train_df[raw_beh_cols], y_train)
    pred_raw_lr = pipe_lr.predict_proba(test_df[raw_beh_cols])[:, 1]

    hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05, l2_regularization=1.0, random_state=42)
    hgb.fit(train_df[raw_beh_cols], y_train)
    pred_hgb = hgb.predict_proba(test_df[raw_beh_cols])[:, 1]

    brier_null = float(brier_score_loss(y_test, np.full_like(y_test, y_train.mean(), dtype=float)))
    bench_rows = []
    for name, preds, interp in [
        ('PAY_1-Only WoE Logit (Baseline)', pred_p1, 'High (1 variable)'),
        ('Raw-Feature L2 Logit (21 vars)', pred_raw_lr, 'Medium (linear, outlier-sensitive)'),
        ('WoE Behavioral Scorecard (11 vars, MLE)', test_pd, 'High (additive lookup table)'),
        ('HistGradientBoosting (21 vars)', pred_hgb, 'Low (black-box tree ensemble)'),
    ]:
        auc_b = float(roc_auc_score(y_test, preds))
        ks_b = float(ks_2samp(preds[y_test == 1], preds[y_test == 0])[0])
        bs_b = float(brier_score_loss(y_test, preds))
        lpd = np.log(np.clip(preds, 1e-6, 1 - 1e-6) / (1.0 - np.clip(preds, 1e-6, 1 - 1e-6)))
        cal_b = sm.Logit(y_test, sm.add_constant(lpd)).fit(disp=False)
        bench_rows.append({
            'Model': name, 'Test_AUC': round(auc_b, 4), 'Test_Gini': round(2 * auc_b - 1, 4),
            'Test_KS_%': round(ks_b * 100, 2), 'Brier_Score': round(bs_b, 4),
            'BSS': round(1.0 - bs_b / brier_null, 4),
            'Cal_Slope': round(float(cal_b.params[1]), 4),
            'Cal_Intercept': round(float(cal_b.params[0]), 4),
            'Interpretability': interp
        })
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(os.path.join(output_dir, 'benchmark_comparison.csv'), index=False)
    print("\n[Benchmark Comparison on Identical Holdout Test Set (n = {:,})]:".format(len(test_df)))
    print(bench_df.to_string(index=False))

    # Paired Bootstrap Delta-AUC Comparison (B=1,000, seed=42)
    rng_cmp = np.random.default_rng(42)
    n_te = len(y_test)
    idx_cmp = rng_cmp.integers(0, n_te, size=(1000, n_te))
    print("\n[Paired Bootstrap Delta-AUC Significance Tests (B = 1,000, Holdout Test Set)]:")
    for cmp_name, p_a, p_b in [
        ('WoE Scorecard minus PAY_1-Only', test_pd, pred_p1),
        ('WoE Scorecard minus Raw L2 Logit', test_pd, pred_raw_lr),
        ('HistGradientBoosting minus WoE Scorecard', pred_hgb, test_pd),
    ]:
        diffs = np.array([roc_auc_score(y_test[r], p_a[r]) - roc_auc_score(y_test[r], p_b[r]) for r in idx_cmp])
        p_two = 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
        print(f"  {cmp_name:<42}: mean={diffs.mean():+.4f}, 95% CI=[{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}], p={p_two:.4f}")

    # Build Siddiqi Scorecard (points0=600, odds0=1/19, pdo=20)
    final_vars = [c[:-4] for c in final_cols]
    selected_bins = {v: bins[v] for v in final_vars}
    coef_map = {col: float(logit_res.params[col]) for col in final_cols}
    card = sc.scorecard(selected_bins, float(logit_res.params['const']), coef_map, points0=600, odds0=1/19, pdo=20)

    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df['PD'] = train_pd
    train_df['Score'] = sc.scorecard_ply(train_df, card)['score'].values
    test_df['PD'] = test_pd
    test_df['Score'] = sc.scorecard_ply(test_df, card)['score'].values

    # Export Scorecard Excel & CSV
    card_frames = []
    for k, v in card.items():
        clean_v = v.drop(columns=[c for c in ['_low', '_high', '_right'] if c in v.columns]).copy()
        clean_v['bin'] = clean_v['bin'].astype(str).str.replace('\n', ' ')
        card_frames.append(clean_v)
    card_df = pd.concat(card_frames, ignore_index=True)
    card_df.to_csv(os.path.join(output_dir, 'credit_scorecard_rules.csv'), index=False)

    save_dataframes_to_xlsx(
        {
            'Scorecard_Rules': card_df,
            'Econometric_Table': est_df,
            'Benchmark_Models': bench_df,
            'Sample_Test_Scores': test_df[['LIMIT_BAL', 'UTIL_RATIO', 'PAY_1', 'MAX_DLQ', 'PD', 'Score', 'target']].head(500),
        },
        os.path.join(output_dir, 'credit_scorecard.xlsx')
    )

    # --- FIGURE 4: Score Distribution & Monotonic Bad Rate ---
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
    sns.histplot(data=test_df[test_df['target'] == 0], x='Score', bins=30, kde=True, stat='density',
                 color='#2980b9', alpha=0.52, edgecolor='#1f618d', label='Non-Default (Good)', ax=axes[0])
    sns.histplot(data=test_df[test_df['target'] == 1], x='Score', bins=30, kde=True, stat='density',
                 color='#e74c3c', alpha=0.48, edgecolor='#922b21', label='Default (Bad)', ax=axes[0])
    axes[0].axvline(520, color='#c0392b', linestyle=':', linewidth=2.0, label='Candidate Freeze Tier (520)')
    axes[0].axvline(550, color='#2c3e50', linestyle='--', linewidth=2.0, label='Candidate Review Tier (550)')
    axes[0].set_title(f'A. Behavioral Score Density (Test Set, n = {len(test_df):,})', fontsize=11.5, fontweight='bold')
    axes[0].set_xlabel('Behavioral Credit Score')
    axes[0].set_ylabel('Density')
    axes[0].legend(loc='upper left', fontsize=8.3)
    axes[0].grid(linestyle='--', alpha=0.4)

    score_bins = [0, 500, 520, 540, 560, 580, 600, 900]
    score_labels = ['<500', '500-519', '520-539', '540-559', '560-579', '580-599', '>=600']
    test_df['Score_Band'] = pd.cut(test_df['Score'], bins=score_bins, labels=score_labels, right=False)
    band_stats = test_df.groupby('Score_Band', observed=False).agg(
        count=('target', 'count'), defaults=('target', 'sum'), bad_rate=('target', 'mean')
    ).reset_index()

    ax2 = axes[1]
    ax2_t = ax2.twinx()
    x_lbls = [f"{r['Score_Band']}\n(n={int(r['count']):,})" for _, r in band_stats.iterrows()]
    ax2.bar(x_lbls, band_stats['count'], color='#bdc3c7', edgecolor='#7f8c8d', alpha=0.75, label='Account Count')
    ax2_t.plot(x_lbls, band_stats['bad_rate'] * 100, color='#c0392b', marker='o', linewidth=2.5, label='Observed Bad Rate (%)')
    for i, r in band_stats.iterrows():
        ax2_t.text(i, r['bad_rate'] * 100 + 2.5, f"{r['bad_rate']*100:.1f}%", color='#c0392b', ha='center', fontweight='bold', fontsize=8.8)
    ax2.set_title('B. Account Volume & Monotonic Default Rate by Score Band', fontsize=11.5, fontweight='bold')
    ax2.set_xlabel('Behavioral Score Band (with Test Account Counts)')
    ax2.set_ylabel('Number of Accounts')
    ax2_t.set_ylabel('Observed Bad Rate (%)', color='#c0392b')
    ax2_t.set_ylim(0, max(band_stats['bad_rate'].max() * 100 * 1.25, 85))
    ax2.tick_params(axis='x', labelsize=8.3)
    ax2.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'fig4_score_distribution.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)

    print("\n[Out-of-Sample Score Summary]:")
    print(f"- Overall: min={test_df['Score'].min():.0f}, max={test_df['Score'].max():.0f}, mean={test_df['Score'].mean():.2f}, sd={test_df['Score'].std():.2f}, median={test_df['Score'].median():.1f}")
    print(f"- Good   : mean={test_df.loc[test_df['target']==0,'Score'].mean():.2f}, sd={test_df.loc[test_df['target']==0,'Score'].std():.2f}")
    print(f"- Bad    : mean={test_df.loc[test_df['target']==1,'Score'].mean():.2f}, sd={test_df.loc[test_df['target']==1,'Score'].std():.2f}")
    print("\n[Score Band Breakdown]:")
    print(band_stats.to_string(index=False))

    return est_df, bench_df, cv_summary, card, card_df, train_df, test_df, band_stats


# ==============================================================================
# STEP 4: VALIDATION, DECILE CALIBRATION (WITH WILSON 95% CIs) & BOOTSTRAP
# ==============================================================================
def _wilson_ci(k, n, z=1.959964):
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def step4_validate_and_calibrate(train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str, fig_dir: str):
    print("\n" + "=" * 80)
    print("STEP 4: DISCRIMINATION, CALIBRATION (WITH 95% CIs) & FIXED-MODEL BOOTSTRAP")
    print("=" * 80)

    y_tr, pd_tr = train_df['target'].values, train_df['PD'].values
    y_te, pd_te = test_df['target'].values, test_df['PD'].values

    auc_tr = float(roc_auc_score(y_tr, pd_tr))
    gini_tr = 2 * auc_tr - 1
    ks_tr = float(ks_2samp(pd_tr[y_tr == 1], pd_tr[y_tr == 0])[0])

    auc_te = float(roc_auc_score(y_te, pd_te))
    gini_te = 2 * auc_te - 1
    ks_te, ks_pval = ks_2samp(pd_te[y_te == 1], pd_te[y_te == 0])

    brier_tr = float(brier_score_loss(y_tr, pd_tr))
    brier_te = float(brier_score_loss(y_te, pd_te))
    brier_null = float(brier_score_loss(y_te, np.full_like(y_te, y_tr.mean(), dtype=float)))
    bss_te = 1.0 - brier_te / brier_null

    # Decile calibration table with Wilson 95% CIs & Hosmer-Lemeshow test
    cal_df = pd.DataFrame({'y': y_te, 'pd': pd_te})
    cal_df['decile'] = pd.qcut(cal_df['pd'], q=10, duplicates='drop')
    cal_grp = cal_df.groupby('decile', observed=False).agg(
        n=('y', 'count'), obs=('y', 'sum'), exp=('pd', 'sum'),
        obs_rate=('y', 'mean'), pred_rate=('pd', 'mean')
    ).reset_index()
    cis = [_wilson_ci(int(r['obs']), int(r['n'])) for _, r in cal_grp.iterrows()]
    cal_grp['ci_low'] = [c[0] for c in cis]
    cal_grp['ci_high'] = [c[1] for c in cis]
    cal_grp['Decile_Num'] = np.arange(1, len(cal_grp) + 1)
    cal_grp.to_csv(os.path.join(output_dir, 'calibration_deciles.csv'), index=False)

    hl_stat = float(np.sum((cal_grp['obs'] - cal_grp['exp'])**2 / (cal_grp['exp'] * (1.0 - cal_grp['exp'] / cal_grp['n']))))
    hl_dof = len(cal_grp) - 2
    hl_pval = float(1.0 - chi2.cdf(hl_stat, hl_dof))

    logit_pd = np.log(np.clip(pd_te, 1e-6, 1 - 1e-6) / (1.0 - np.clip(pd_te, 1e-6, 1 - 1e-6)))
    cal_reg = sm.Logit(y_te, sm.add_constant(logit_pd)).fit(disp=False)
    cal_intercept, cal_slope = float(cal_reg.params[0]), float(cal_reg.params[1])

    # Partition Homogeneity PSI
    q_edges = np.unique(np.quantile(train_df['Score'].values, np.linspace(0, 1, 11)))
    q_edges[0], q_edges[-1] = -np.inf, np.inf
    tr_pct = np.clip(np.histogram(train_df['Score'].values, bins=q_edges)[0] / len(train_df), 1e-6, None)
    te_pct = np.clip(np.histogram(test_df['Score'].values, bins=q_edges)[0] / len(test_df), 1e-6, None)
    psi_val = float(np.sum((te_pct - tr_pct) * np.log(te_pct / tr_pct)))

    # KS peak location
    df_ks = test_df[['PD', 'Score', 'target']].sort_values(by='PD', ascending=False).reset_index(drop=True)
    df_ks['cum_bad'] = (df_ks['target'] == 1).cumsum() / (df_ks['target'] == 1).sum()
    df_ks['cum_good'] = (df_ks['target'] == 0).cumsum() / (df_ks['target'] == 0).sum()
    df_ks['ks_diff'] = (df_ks['cum_bad'] - df_ks['cum_good']).abs()
    df_ks['pct_pop'] = (df_ks.index + 1) / len(df_ks)
    max_ks_idx = df_ks['ks_diff'].idxmax()
    ks_peak_pop = float(df_ks.loc[max_ks_idx, 'pct_pop'])
    ks_peak_score = float(df_ks.loc[max_ks_idx, 'Score'])
    ks_peak_pd = float(df_ks.loc[max_ks_idx, 'PD'])
    ks_peak_bad = float(df_ks.loc[max_ks_idx, 'cum_bad'])
    ks_peak_good = float(df_ks.loc[max_ks_idx, 'cum_good'])

    # --- FIGURE 5: 3-Panel Validation & Calibration (with Wilson 95% Error Bars!) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    fpr, tpr, _ = roc_curve(y_te, pd_te)
    axes[0].plot(fpr, tpr, color='#2980b9', linewidth=2.3, label=f'ROC (AUC={auc_te:.4f}, Gini={gini_te:.4f})')
    axes[0].plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random (AUC=0.50)')
    axes[0].fill_between(fpr, tpr, fpr, color='#3498db', alpha=0.14)
    axes[0].set_title('A. ROC Curve (Test Set)', fontsize=11.5, fontweight='bold')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].legend(loc='lower right', fontsize=8.5)
    axes[0].grid(linestyle='--', alpha=0.4)

    axes[1].plot(df_ks['pct_pop'] * 100, df_ks['cum_bad'] * 100, color='#e74c3c', linewidth=2.3, label='Cumulative Defaults (Bad)')
    axes[1].plot(df_ks['pct_pop'] * 100, df_ks['cum_good'] * 100, color='#27ae60', linewidth=2.3, label='Cumulative Non-Defaults (Good)')
    axes[1].vlines(ks_peak_pop * 100, ks_peak_good * 100, ks_peak_bad * 100, color='#2c3e50', linestyle='--', linewidth=2.0,
                   label=f'Max KS={ks_te*100:.2f}% @ {ks_peak_pop*100:.1f}%')
    axes[1].set_title('B. Kolmogorov-Smirnov Separation', fontsize=11.5, fontweight='bold')
    axes[1].set_xlabel('Portfolio Ranked by Risk (%)')
    axes[1].set_ylabel('Cumulative Proportion (%)')
    axes[1].legend(loc='lower right', fontsize=8.5)
    axes[1].grid(linestyle='--', alpha=0.4)

    yerr_low = cal_grp['obs_rate'] - cal_grp['ci_low']
    yerr_high = cal_grp['ci_high'] - cal_grp['obs_rate']
    axes[2].plot([0, 0.80], [0, 0.80], color='gray', linestyle='--', linewidth=1.6, label='Perfect Calibration (45 deg)')
    axes[2].errorbar(
        cal_grp['pred_rate'], cal_grp['obs_rate'], yerr=[yerr_low, yerr_high],
        fmt='o-', color='#8e44ad', ecolor='#8e44ad', elinewidth=1.4, capsize=3.5, linewidth=2.1, markersize=5.8,
        label=f'Test Deciles (+/-95% Wilson CI)\nBrier={brier_te:.4f}, Slope={cal_slope:.3f}'
    )
    axes[2].set_title('C. Probability Calibration (Test Deciles)', fontsize=11.5, fontweight='bold')
    axes[2].set_xlabel('Mean Predicted 1-Month PD')
    axes[2].set_ylabel('Observed Default Rate')
    axes[2].set_xlim(0, 0.80)
    axes[2].set_ylim(0, 0.80)
    axes[2].legend(loc='upper left', fontsize=8.2)
    axes[2].grid(linestyle='--', alpha=0.4)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'fig5_validation_calibration.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)

    # Fixed-model Evaluation Bootstrap on Holdout Test Set (B=1,000, seeds 0..999)
    boot_gini = []
    for i in range(1000):
        samp = resample(test_df[['target', 'PD']], replace=True, n_samples=len(test_df), random_state=i)
        boot_gini.append(2 * roc_auc_score(samp['target'], samp['PD']) - 1)
    ci_low, ci_high = float(np.percentile(boot_gini, 2.5)), float(np.percentile(boot_gini, 97.5))
    mean_boot_gini = float(np.mean(boot_gini))

    # --- FIGURE 6: Fixed-Model Evaluation Bootstrap Gini ---
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.hist(boot_gini, bins=30, color='#3498db', edgecolor='#2c3e50', alpha=0.82)
    ax.axvline(ci_low, color='#e74c3c', linestyle='--', linewidth=2.0, label=f'2.5th Percentile ({ci_low:.4f})')
    ax.axvline(ci_high, color='#e74c3c', linestyle='--', linewidth=2.0, label=f'97.5th Percentile ({ci_high:.4f})')
    ax.axvline(mean_boot_gini, color='#2c3e50', linestyle='-', linewidth=2.0, label=f'Bootstrap Mean ({mean_boot_gini:.4f})')
    ax.axvline(0.40, color='#27ae60', linestyle=':', linewidth=2.0, label='Industry Reference Benchmark (0.40)')
    ax.set_title('Fixed-Model Bootstrap Distribution of Test Gini (B = 1,000 Resamples)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Gini Coefficient')
    ax.set_ylabel('Frequency')
    ax.legend(loc='upper left', fontsize=8.8)
    ax.grid(linestyle='--', alpha=0.4)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'fig6_bootstrap_gini.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)

    print(f"- Train: AUC={auc_tr:.4f}, Gini={gini_tr:.4f}, KS={ks_tr:.4f}, Brier={brier_tr:.4f}")
    print(f"- Test : AUC={auc_te:.4f}, Gini={gini_te:.4f}, KS={ks_te:.4f} (p={ks_pval:.2e}) @ {ks_peak_pop*100:.2f}% (Score~{ks_peak_score:.0f}, PD~{ks_peak_pd*100:.2f}%)")
    print(f"- Fixed-Model Bootstrap 95% CI of Test Gini (B=1,000): [{ci_low:.4f}, {ci_high:.4f}] (Mean={mean_boot_gini:.4f})")
    print(f"- Calibration (Test): Mean Pred PD={pd_te.mean()*100:.2f}% vs Obs={y_te.mean()*100:.2f}% | Brier={brier_te:.4f} vs Null={brier_null:.4f} (BSS={bss_te:.4f})")
    print(f"- Cox Calibration Slope={cal_slope:.4f}, Intercept={cal_intercept:.4f} | Hosmer-Lemeshow chi2={hl_stat:.2f} (df={hl_dof}, p={hl_pval:.4f})")
    print(f"- Train-Test Partition Homogeneity PSI={psi_val:.6f}")
    print("\n[Calibration Deciles (Test Set)]:")
    print(cal_grp[['Decile_Num', 'n', 'obs', 'exp', 'obs_rate', 'pred_rate', 'ci_low', 'ci_high']].to_string(index=False))

    return {
        'auc_tr': auc_tr, 'gini_tr': gini_tr, 'ks_tr': ks_tr, 'brier_tr': brier_tr,
        'auc_te': auc_te, 'gini_te': gini_te, 'ks_te': ks_te, 'ks_pval': ks_pval,
        'ks_peak_pop': ks_peak_pop, 'ks_peak_score': ks_peak_score, 'ks_peak_pd': ks_peak_pd,
        'ci_low': ci_low, 'ci_high': ci_high, 'mean_boot_gini': mean_boot_gini,
        'brier_te': brier_te, 'brier_null': brier_null, 'bss_te': bss_te,
        'mean_pred_pd': float(pd_te.mean()), 'obs_bad_rate': float(y_te.mean()),
        'cal_slope': cal_slope, 'cal_intercept': cal_intercept,
        'hl_stat': hl_stat, 'hl_dof': hl_dof, 'hl_pval': hl_pval,
        'psi_partition': psi_val, 'cal_grp': cal_grp
    }


# ==============================================================================
# STEP 5: WEIGHTED-BOOTSTRAP MIX SENSITIVITY + ILLUSTRATIVE VASICEK/ASRF MODEL
# ==============================================================================
def step5_stress_sensitivity_and_vasicek(test_df: pd.DataFrame, output_dir: str, fig_dir: str, B_boot: int = 1000, M_mc: int = 100000):
    print("\n" + "=" * 80)
    print("STEP 5: PORTFOLIO-MIX SENSITIVITY & ILLUSTRATIVE VASICEK / ASRF TAIL RISK")
    print("=" * 80)

    test_df = test_df.copy()
    LGD = 0.85
    neg_bal_n = int((test_df['BILL_AMT1'] < 0).sum())
    test_df['EAD'] = test_df['BILL_AMT1'].clip(lower=0)
    test_df['EL'] = test_df['PD'] * LGD * test_df['EAD']

    base_ead = float(test_df['EAD'].sum())
    base_el = float(test_df['EL'].sum())
    base_el_rate = base_el / base_ead

    fragile = (test_df['UTIL_RATIO'] > 0.80) | (test_df['PAY_1'] > 0)
    fragile_n = int(fragile.sum())
    fragile_share = float(fragile.mean())
    mean_ead_frag = float(test_df.loc[fragile, 'EAD'].mean())
    mean_ead_safe = float(test_df.loc[~fragile, 'EAD'].mean())

    print(f"- Baseline Test EAD: NT$ {base_ead:,.0f} (Negative balances clipped: {neg_bal_n})")
    print(f"- Baseline 1-Month PiT EL (LGD=85%): NT$ {base_el:,.0f} ({base_el_rate*100:.2f}% of EAD)")
    print(f"- Fragile cohort (UTIL>80% or PAY_1>0): {fragile_n:,} ({fragile_share*100:.2f}%), Mean EAD=NT$ {mean_ead_frag:,.0f} vs Non-fragile=NT$ {mean_ead_safe:,.0f}")

    # 5A. EAD-Normalized Weighted Bootstrap Portfolio-Mix Sensitivity
    el_arr = test_df['EL'].values
    ead_arr = test_df['EAD'].values
    n = len(test_df)
    sens_rows = []
    norm_el_dists = {}

    for label, w in [('Baseline (w=1.0)', 1.0), ('Mild Mix Shift (w=1.5)', 1.5), ('Moderate Mix Shift (w=2.0)', 2.0), ('Severe Mix Shift (w=3.0)', 3.0)]:
        wts = np.where(fragile.values, w, 1.0)
        probs = wts / wts.sum()
        frag_prob_after = float(probs[fragile.values].sum())
        rng = np.random.default_rng(42)
        raw_els, sim_eads, el_rates, norm_els = np.empty(B_boot), np.empty(B_boot), np.empty(B_boot), np.empty(B_boot)
        for b in range(B_boot):
            idx = rng.choice(n, size=n, replace=True, p=probs)
            s_el, s_ead = el_arr[idx].sum(), ead_arr[idx].sum()
            rate = s_el / s_ead
            raw_els[b], sim_eads[b], el_rates[b], norm_els[b] = s_el, s_ead, rate, rate * base_ead
        norm_el_dists[w] = norm_els
        sens_rows.append({
            'Scenario': label, 'Weight_w': w, 'Fragile_Draw_Share_%': round(frag_prob_after * 100, 2),
            'Mean_Sim_EAD': float(sim_eads.mean()), 'EAD_Inflation_%': (sim_eads.mean() / base_ead - 1.0) * 100,
            'Raw_Mean_EL': float(raw_els.mean()), 'Raw_EL_Change_%': (raw_els.mean() / base_el - 1.0) * 100,
            'Norm_EL_Rate_%': float(el_rates.mean() * 100), 'Norm_Mean_EL': float(norm_els.mean()),
            'Norm_EL_Change_%': (norm_els.mean() / base_el - 1.0) * 100,
            'Norm_P99_EL': float(np.percentile(norm_els, 99)), 'Norm_P99_Change_%': (np.percentile(norm_els, 99) / base_el - 1.0) * 100,
        })

    # Alternative fragile cohort definition sensitivity check (PAY_1 > 0 only, w=3.0)
    frag_alt = (test_df['PAY_1'] > 0).values
    wts_alt = np.where(frag_alt, 3.0, 1.0)
    probs_alt = wts_alt / wts_alt.sum()
    rng_alt = np.random.default_rng(42)
    alt_norm = np.array([(el_arr[idx].sum() / ead_arr[idx].sum()) * base_ead for idx in (rng_alt.choice(n, size=n, replace=True, p=probs_alt) for _ in range(B_boot))])
    alt_pct = (alt_norm.mean() / base_el - 1.0) * 100
    print(f"- Alternative fragile definition sensitivity (PAY_1 > 0 only, n={frag_alt.sum():,}, w=3.0): EAD-Norm EL = NT$ {alt_norm.mean():,.0f} ({alt_pct:+.2f}%)")

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(os.path.join(output_dir, 'stress_sensitivity_weighted_bootstrap.csv'), index=False)
    print("\n[5A. EAD-Normalized Weighted-Bootstrap Portfolio-Mix Sensitivity (B = 1,000)]:")
    print(sens_df[['Scenario', 'Fragile_Draw_Share_%', 'EAD_Inflation_%', 'Raw_EL_Change_%', 'Norm_EL_Rate_%', 'Norm_Mean_EL', 'Norm_EL_Change_%', 'Norm_P99_EL']].to_string(index=False))

    # 5B. Illustrative One-Factor Vasicek MC (M=100,000) & ASRF (rho=0.04 QRRE reference)
    rho = 0.04
    pds = np.clip(test_df['PD'].values, 1e-6, 1 - 1e-6)
    thresh = norm.ppf(pds)
    asrf = {}
    for alpha in [0.99, 0.999]:
        cond_pd = norm.cdf((thresh + np.sqrt(rho) * norm.ppf(alpha)) / np.sqrt(1.0 - rho))
        var_a = float(np.sum(cond_pd * LGD * ead_arr))
        ul_a = var_a - base_el
        asrf[alpha] = {'var': var_a, 'var_pct_ead': var_a / base_ead * 100, 'ul': ul_a, 'ul_pct_ead': ul_a / base_ead * 100}

    rng = np.random.default_rng(42)
    mc_losses = np.empty(M_mc, dtype=np.float64)
    thresh_f32 = thresh.astype(np.float32)
    lgd_ead = (LGD * ead_arr).astype(np.float64)
    sqrt_rho, sqrt_1m_rho = np.float32(np.sqrt(rho)), np.float32(np.sqrt(1.0 - rho))
    batch = 1000
    for start in range(0, M_mc, batch):
        bsz = min(batch, M_mc - start)
        Z = rng.standard_normal((bsz, 1), dtype=np.float32)
        eps = rng.standard_normal((bsz, n), dtype=np.float32)
        A_lat = sqrt_rho * Z + sqrt_1m_rho * eps
        mc_losses[start:start + bsz] = (A_lat <= thresh_f32[None, :]).astype(np.float64) @ lgd_ead

    mc_mean, mc_sd = float(mc_losses.mean()), float(mc_losses.std())
    mc_var99, mc_var999 = float(np.percentile(mc_losses, 99)), float(np.percentile(mc_losses, 99.9))
    mc_es99 = float(mc_losses[mc_losses >= mc_var99].mean())
    mc_ul99, mc_ul999 = mc_var99 - mc_mean, mc_var999 - mc_mean
    asrf_999_dt = asrf[0.999]['var'] * (0.90 / LGD)
    asrf_ul999_dt = asrf_999_dt - base_el * (0.90 / LGD)

    print(f"\n[5B. Illustrative One-Factor Vasicek MC (M={M_mc:,}, rho={rho:.2f}) vs. Analytical ASRF]:")
    print(f"- MC Mean Loss E[L]    : NT$ {mc_mean:,.0f} ({mc_mean/base_ead*100:.2f}% EAD, SD=NT$ {mc_sd:,.0f})")
    print(f"- MC VaR_99%(L)        : NT$ {mc_var99:,.0f} ({mc_var99/base_ead*100:.2f}% EAD) | UL_99% = NT$ {mc_ul99:,.0f} ({mc_ul99/base_ead*100:.2f}% EAD)")
    print(f"- MC ES_99%(L)         : NT$ {mc_es99:,.0f} ({mc_es99/base_ead*100:.2f}% EAD)")
    print(f"- MC VaR_99.9%(L)      : NT$ {mc_var999:,.0f} ({mc_var999/base_ead*100:.2f}% EAD) | UL_99.9% = NT$ {mc_ul999:,.0f} ({mc_ul999/base_ead*100:.2f}% EAD)")
    print(f"- Analytical ASRF 99%  : VaR = NT$ {asrf[0.99]['var']:,.0f} ({asrf[0.99]['var_pct_ead']:.2f}% EAD) | UL = NT$ {asrf[0.99]['ul']:,.0f} ({asrf[0.99]['ul_pct_ead']:.2f}% EAD)")
    print(f"- Analytical ASRF 99.9%: VaR = NT$ {asrf[0.999]['var']:,.0f} ({asrf[0.999]['var_pct_ead']:.2f}% EAD) | UL = NT$ {asrf[0.999]['ul']:,.0f} ({asrf[0.999]['ul_pct_ead']:.2f}% EAD)")
    print(f"- Downturn LGD=90% ASRF 99.9%: VaR = NT$ {asrf_999_dt:,.0f} | UL = NT$ {asrf_ul999_dt:,.0f}")

    # --- FIGURE 7: Dual-Panel Sensitivity & Illustrative Vasicek Loss Distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4))
    palette_w = {1.0: '#27ae60', 1.5: '#3498db', 2.0: '#f39c12', 3.0: '#e74c3c'}
    labels_w = {
        1.0: f'Baseline (w=1.0): {norm_el_dists[1.0].mean()/1e6:.2f}M',
        1.5: f'Mild (w=1.5): {norm_el_dists[1.5].mean()/1e6:.2f}M (+{sens_df.loc[1,"Norm_EL_Change_%"]:.1f}%)',
        2.0: f'Moderate (w=2.0): {norm_el_dists[2.0].mean()/1e6:.2f}M (+{sens_df.loc[2,"Norm_EL_Change_%"]:.1f}%)',
        3.0: f'Severe (w=3.0): {norm_el_dists[3.0].mean()/1e6:.2f}M (+{sens_df.loc[3,"Norm_EL_Change_%"]:.1f}%)',
    }
    for w in [1.0, 1.5, 2.0, 3.0]:
        axes[0].hist(norm_el_dists[w] / 1e6, bins=26, color=palette_w[w], alpha=0.58, edgecolor='black', linewidth=0.5, label=labels_w[w])
    axes[0].set_title('A. EAD-Normalized Portfolio-Mix EL Sensitivity', fontsize=11.5, fontweight='bold')
    axes[0].set_xlabel('EAD-Normalized Portfolio Expected Loss (Million NT$)')
    axes[0].set_ylabel('Frequency (B = 1,000 Draws)')
    axes[0].legend(loc='upper right', fontsize=8.3)
    axes[0].grid(linestyle='--', alpha=0.4)

    axes[1].hist(mc_losses / 1e6, bins=55, color='#5dade2', edgecolor='#1b4f72', alpha=0.80, density=True, label='Simulated Loss L (Vasicek MC)')
    axes[1].axvline(mc_mean / 1e6, color='#1e8449', linestyle='-', linewidth=2.2, label=f'E[L] = {mc_mean/1e6:.2f}M ({mc_mean/base_ead*100:.1f}% EAD)')
    axes[1].axvline(mc_var99 / 1e6, color='#e67e22', linestyle='--', linewidth=2.2, label=f'VaR 99%(L) = {mc_var99/1e6:.2f}M (UL={mc_ul99/1e6:.2f}M)')
    axes[1].axvline(mc_var999 / 1e6, color='#c0392b', linestyle='-.', linewidth=2.3, label=f'VaR 99.9%(L) = {mc_var999/1e6:.2f}M (UL={mc_ul999/1e6:.2f}M)')
    axes[1].set_title(rf'B. Illustrative Correlated Loss $L$ (Vasicek MC, $\rho=0.04$, M={M_mc:,})', fontsize=11.5, fontweight='bold')
    axes[1].set_xlabel('Realized Portfolio Loss L (Million NT$)')
    axes[1].set_ylabel('Probability Density')
    axes[1].legend(loc='upper right', fontsize=8.3)
    axes[1].grid(linestyle='--', alpha=0.4)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'fig7_stress_testing_vasicek.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)

    return sens_df, {
        'base_ead': base_ead, 'base_el': base_el, 'base_el_rate': base_el_rate, 'neg_bal_n': neg_bal_n,
        'fragile_n': fragile_n, 'fragile_share': fragile_share, 'mean_ead_frag': mean_ead_frag, 'mean_ead_safe': mean_ead_safe,
        'alt_frag_el_mean': float(alt_norm.mean()), 'alt_frag_pct': float(alt_pct),
        'mc_mean': mc_mean, 'mc_sd': mc_sd, 'mc_var99': mc_var99, 'mc_ul99': mc_ul99, 'mc_es99': mc_es99,
        'mc_var999': mc_var999, 'mc_ul999': mc_ul999, 'asrf_99': asrf[0.99], 'asrf_999': asrf[0.999],
        'asrf_999_dt': asrf_999_dt, 'asrf_ul999_dt': asrf_ul999_dt
    }, test_df


# ==============================================================================
# STEP 6: CANDIDATE BEHAVIORAL THRESHOLDS & PIPELINE ROADMAP
# ==============================================================================
def step6_candidate_thresholds(test_df: pd.DataFrame, output_dir: str):
    print("\n" + "=" * 80)
    print("STEP 6: CANDIDATE BEHAVIORAL INTERVENTION THRESHOLDS (TEST SET)")
    print("=" * 80)

    LGD = 0.85
    cutoffs = [500, 520, 540, 550, 555, 560, 580]
    total_n = len(test_df)
    total_bads = int((test_df['target'] == 1).sum())
    rows = []

    for c in cutoffs:
        retained = test_df[test_df['Score'] >= c]
        flagged = test_df[test_df['Score'] < c]
        n_flag = len(flagged)
        def_flag = int(flagged['target'].sum())
        rows.append({
            'Candidate_Score': c,
            'Accounts_Flagged_n': n_flag,
            'Flagged_Share_%': round(n_flag / total_n * 100, 2),
            'Defaults_Captured_n': def_flag,
            'Capture_Rate_Recall_%': round(def_flag / total_bads * 100, 2),
            'Flagged_Bad_Rate_Precision_%': round(flagged['target'].mean() * 100, 2) if n_flag > 0 else 0.0,
            'Retained_Active_%': round(len(retained) / total_n * 100, 2),
            'Retained_Bad_Rate_%': round(retained['target'].mean() * 100, 2) if len(retained) > 0 else 0.0,
            'Illust_Contrib_r20_M': round(float((((1.0 - retained['PD']) * 0.20 - retained['PD'] * LGD) * retained['EAD']).sum()) / 1e6, 2),
            'Illust_Contrib_r25_M': round(float((((1.0 - retained['PD']) * 0.25 - retained['PD'] * LGD) * retained['EAD']).sum()) / 1e6, 2),
        })

    cutoff_df = pd.DataFrame(rows)
    cutoff_df.to_csv(os.path.join(output_dir, 'cutoff_analysis.csv'), index=False)

    green = test_df[test_df['Score'] >= 550]
    amber = test_df[(test_df['Score'] >= 520) & (test_df['Score'] < 550)]
    red = test_df[test_df['Score'] < 520]
    tiers = {
        'green': {'n': len(green), 'share': len(green)/total_n*100, 'bad_rate': green['target'].mean()*100, 'defaults': int(green['target'].sum()), 'ead_m': green['EAD'].sum()/1e6},
        'amber': {'n': len(amber), 'share': len(amber)/total_n*100, 'bad_rate': amber['target'].mean()*100, 'defaults': int(amber['target'].sum()), 'ead_m': amber['EAD'].sum()/1e6},
        'red':   {'n': len(red),   'share': len(red)/total_n*100,   'bad_rate': red['target'].mean()*100,   'defaults': int(red['target'].sum()),   'ead_m': red['EAD'].sum()/1e6},
    }

    print(cutoff_df.to_string(index=False))
    print("\n[Candidate Three-Tier Behavioral Zones (520 / 550)]:")
    for k, v in tiers.items():
        print(f"  {k.upper():<5}: n={v['n']:,} ({v['share']:.2f}%), Defaults={v['defaults']:,} ({v['bad_rate']:.2f}% bad rate), EAD=NT$ {v['ead_m']:.2f}M")

    return cutoff_df, tiers


def generate_pipeline_roadmap(fig_dir: str):
    """Generate the leakage-free 5-step analytical pipeline diagram (fig0_pipeline_roadmap.png)."""
    fig, ax = plt.subplots(figsize=(13.2, 2.4))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 2.4)
    ax.axis('off')

    steps = [
        ("STEP 1", "Audit & Stratified\nSplit First", "N=30,000 unique IDs;\n70/30 split BEFORE\nfitting any transforms", "#1B365D"),
        ("STEP 2", "Train-Only Binning\n& WoE / IV", "Fit bins & WoE on\nTrain only; inside-fold\n5-fold CV check", "#24527A"),
        ("STEP 3", "Pruned Scorecard\n& Benchmarks", "VIF & sign pruning ->\n11 MLE vars vs 3\nbenchmark models", "#2E6F95"),
        ("STEP 4", "Freeze & Single\nTest Evaluation", "AUC=0.762, KS=39.8%;\nCalibration + Wilson CI;\nFixed-model Bootstrap", "#3A86A8"),
        ("STEP 5", "Sensitivity &\nCandidate Policy", "EAD-Norm mix shifts;\nIllustrative Vasicek;\nPilot-ready thresholds", "#1E8449"),
    ]
    box_w, box_h, y0 = 2.22, 1.78, 0.25
    xs = [0.15 + i * 2.62 for i in range(5)]

    for i, (st, title, desc, col) in enumerate(steps):
        x = xs[i]
        ax.add_patch(FancyBboxPatch((x, y0), box_w, box_h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor="#F7F9FC", edgecolor=col, linewidth=1.8))
        ax.add_patch(FancyBboxPatch((x, y0 + box_h - 0.42), box_w, 0.42, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor=col, edgecolor=col, linewidth=1.0))
        ax.text(x + box_w / 2, y0 + box_h - 0.20, st, ha='center', va='center', color='white', fontsize=9.2, fontweight='bold')
        ax.text(x + box_w / 2, y0 + 0.98, title, ha='center', va='center', color='#1B365D', fontsize=9.6, fontweight='bold', linespacing=1.15)
        ax.text(x + box_w / 2, y0 + 0.36, desc, ha='center', va='center', color='#34495E', fontsize=7.8, linespacing=1.22)
        if i < 4:
            ax.annotate('', xy=(xs[i + 1] - 0.05, y0 + box_h / 2), xytext=(x + box_w + 0.05, y0 + box_h / 2),
                        arrowprops=dict(arrowstyle='-|>,head_width=0.28,head_length=0.32', color='#5D6D7E', lw=2.0))

    plt.title("Leakage-Free Behavioral Credit Risk Modeling & Sensitivity Pipeline", fontsize=11.5, fontweight='bold', color='#1B365D', pad=6)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'fig0_pipeline_roadmap.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)
