# src/hypothesis_tests.py
import pandas as pd
from scipy import stats


def run_chi2_frequency_test(df: pd.DataFrame, group_col: str,
                            cat_a: str, cat_b: str):
    """Runs a Chi-Square test on claim frequency between two groups."""
    # Filter for our two comparison groups
    sub_df = df[df[group_col].isin([cat_a, cat_b])].copy()
    sub_df['HadClaim'] = sub_df['TotalClaims'] > 0

    # Create contingency table
    contingency_table = pd.crosstab(sub_df[group_col], sub_df['HadClaim'])

    chi2, p_val, dof, expected = stats.chi2_contingency(contingency_table)
    return chi2, p_val


def run_two_sample_t_test(df: pd.DataFrame, group_col: str,
                          cat_a: str, cat_b: str, kpi_col: str,
                          conditional_greater_than_zero=False):
    """Runs a two-sample independent t-test on numerical KPIs."""
    group_a_data = df[df[group_col] == cat_a]
    group_b_data = df[df[group_col] == cat_b]

    if conditional_greater_than_zero:
        group_a_series = group_a_data[group_a_data[kpi_col] > 0][kpi_col]
        group_b_series = group_b_data[group_b_data[kpi_col] > 0][kpi_col]
    else:
        group_a_series = group_a_data[kpi_col]
        group_b_series = group_b_data[kpi_col]

    t_stat, p_val = stats.ttest_ind(group_a_series, group_b_series,
                                    equal_var=False)
    return t_stat, p_val
