"""
File: main.py
Description: Single-source-of-truth execution pipeline for the Behavioral Credit
             Scorecard, Benchmark Comparison, Calibration, Sensitivity Stress Testing,
             and Illustrative Vasicek / ASRF Tail-Risk Analysis.
"""

import os
import sys
import numpy as np
import pandas as pd
from Scorecard import (
    step1_load_audit_and_clean,
    step2_binning_and_woe,
    step3_scorecard_cv_and_benchmarks,
    step4_validate_and_calibrate,
    step5_stress_sensitivity_and_vasicek,
    step6_candidate_thresholds,
    generate_pipeline_roadmap,
)

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


def print_descriptive_stats(df: pd.DataFrame):
    print("\n" + "=" * 80)
    print(f"DESCRIPTIVE STATISTICS ON PRIMARY DATASET (N = {len(df):,})")
    print("=" * 80)
    num_vars = ['LIMIT_BAL', 'AGE', 'PAY_1', 'MAX_DLQ', 'BILL_AMT1', 'PAY_AMT1', 'UTIL_RATIO']
    rows = []
    for v in num_vars:
        s = df[v]
        rows.append({
            'Variable': v, 'Mean': s.mean(), 'Std': s.std(), 'Median': s.median(),
            'Min': s.min(), 'Max': s.max(), 'Skew': s.skew(), 'ExKurt': s.kurt()
        })
    print(pd.DataFrame(rows).to_string(index=False))


def print_worked_examples(test_df: pd.DataFrame, card: dict):
    def explain_client(row):
        base = int(card['basepoints']['points'].iloc[0])
        total = base
        details = [('Basepoints', 'All Existing Accounts', base)]
        for var, bdf in card.items():
            if var == 'basepoints':
                continue
            edges = list(bdf['_low'].values) + [bdf['_high'].iloc[-1]]
            right = bool(bdf['_right'].iloc[0])
            side = 'left' if right else 'right'
            idx = int(np.searchsorted(edges[1:-1], float(row[var]), side=side))
            pts = int(bdf['points'].iloc[idx])
            b_lbl = str(bdf['bin'].iloc[idx]).replace('\n', ' ')
            total += pts
            val_str = f"{row[var]*100:.1f}%" if var == 'UTIL_RATIO' else f"{row[var]:,.0f}"
            details.append((var, f"{val_str} -> {b_lbl}", pts))
        return total, details

    cA = test_df[(test_df['Score'] >= 580) & (test_df['Score'] <= 592) & (test_df['PAY_1'] == 0) &
                 (test_df['MAX_DLQ'] == 0) & (test_df['LIMIT_BAL'] >= 200000) &
                 (test_df['UTIL_RATIO'] > 0.05) & (test_df['UTIL_RATIO'] <= 0.30)].iloc[0]
    totA, detA = explain_client(cA)
    top4_A = sum(p for v, _, p in detA if v in ('Basepoints', 'PAY_1', 'MAX_DLQ', 'LIMIT_BAL', 'UTIL_RATIO'))
    print(f"\n[WORKED EXAMPLE — CLIENT A (Green Tier, Score={totA}, PD={cA['PD']*100:.2f}%, target={int(cA['target'])})]:")
    for d in detA:
        print(" ", d)
    print(f"  Base+Top4={top4_A}, Other 7={totA-top4_A:+d}, Total={totA}")

    cB = test_df[(test_df['Score'] >= 480) & (test_df['Score'] <= 496) & (test_df['PAY_1'] >= 2) &
                 (test_df['MAX_DLQ'] >= 2) & (test_df['LIMIT_BAL'] < 45000) &
                 (test_df['UTIL_RATIO'] > 1.0)].iloc[0]
    totB, detB = explain_client(cB)
    top4_B = sum(p for v, _, p in detB if v in ('Basepoints', 'PAY_1', 'MAX_DLQ', 'LIMIT_BAL', 'UTIL_RATIO'))
    print(f"\n[WORKED EXAMPLE — CLIENT B (Red Tier, Score={totB}, PD={cB['PD']*100:.2f}%, target={int(cB['target'])})]:")
    for d in detB:
        print(" ", d)
    print(f"  Base+Top4={top4_B}, Other 7={totB-top4_B:+d}, Total={totB}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, 'data', 'default of credit card clients.xls')
    output_dir = os.path.join(base_dir, 'outputs')
    fig_dir = os.path.join(output_dir, 'figures_en')
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # Step 1: Primary Option A (Full N = 30,000 unique IDs — zero duplicate IDs verified)
    df, train_df, test_df, audit = step1_load_audit_and_clean(data_path, test_size=0.3, random_state=42, drop_feature_dups=False)
    print_descriptive_stats(df)

    # Step 2: Domain-Aligned Binning & WoE/IV (fit strictly on Training set)
    bins, iv_df, cand_vars, tr_w, te_w, final_cols, logit_res, pruned_log = step2_binning_and_woe(
        df, train_df, test_df, output_dir, fig_dir
    )

    # Step 3: Scorecard, Inside-Fold Leakage-Free CV & Benchmark Comparison
    est_df, bench_df, cv_summary, card, card_df, train_df, test_df, band_stats = step3_scorecard_cv_and_benchmarks(
        train_df, test_df, tr_w, te_w, bins, final_cols, logit_res, pruned_log, output_dir, fig_dir
    )

    print("\n[Scorecard Lookup Rules — Basepoints & Top 4 Behavioral Drivers]:")
    for var in ['basepoints', 'PAY_1', 'MAX_DLQ', 'LIMIT_BAL', 'UTIL_RATIO']:
        if var in card:
            sub = card[var]
            cols_show = [c for c in ['variable', 'bin', 'count_distr', 'badprob', 'woe', 'points'] if c in sub.columns]
            print(sub[cols_show].to_string(index=False))

    print_worked_examples(test_df, card)

    # Step 4: Validation, Decile Calibration (+Wilson 95% CIs) & Fixed-Model Bootstrap
    val_metrics = step4_validate_and_calibrate(train_df, test_df, output_dir, fig_dir)

    # Step 5: EAD-Normalized Portfolio-Mix Sensitivity + Illustrative Vasicek/ASRF (M=100,000)
    sens_df, vasicek_summary, test_df = step5_stress_sensitivity_and_vasicek(
        test_df, output_dir, fig_dir, B_boot=1000, M_mc=100000
    )

    # Step 6: Candidate Behavioral Thresholds & Pipeline Roadmap
    cutoff_df, tiers = step6_candidate_thresholds(test_df, output_dir)
    generate_pipeline_roadmap(fig_dir)

    print("\n" + "=" * 80)
    print("SINGLE-SOURCE-OF-TRUTH PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == '__main__':
    main()
