# -*- coding: utf-8 -*-
"""
Milestone 2: Validation Metrics & Statistics Suite
- Information Coefficient (IC) & rank correlation analysis
- Decile / Quantile division & spread analysis
- Advanced Statistics: PSR, DSR, CSCV, Block Bootstrap
- Diagnostic: Gross-to-Net Return Waterfall Charting (data layout)
"""

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from typing import Dict, List, Tuple

class StatisticalSuite:
    """
    Advanced Quantitative Statistics Module.
    Implementation of Prado's DSR, PSR, and multiple testing adjustments.
    """
    @staticmethod
    def calculate_psr(observed_sharpe: float, skewness: float, kurtosis: float, 
                      n_periods: int, benchmark_sharpe: float = 0.0) -> float:
        """
        Calculates Probabilistic Sharpe Ratio (PSR) to check confidence
        against a specific benchmark Sharpe.
        """
        # Convert annualized Sharpe to daily/period scale for standard error calculations
        # Assumes daily input scaled to annual. Standard error formula requires the period-wise metrics.
        sr_period = observed_sharpe / np.sqrt(252.0)
        sr_benchmark_period = benchmark_sharpe / np.sqrt(252.0)
        
        # Standard error of Sharpe Ratio
        variance_of_sr = (1.0 + 0.5 * (sr_period ** 2) - skewness * sr_period + 
                           ((kurtosis - 3.0) / 4.0) * (sr_period ** 2)) / (n_periods - 1)
        
        std_err = np.sqrt(max(variance_of_sr, 1e-10))
        
        # Calculate t-statistic
        t_stat = (sr_period - sr_benchmark_period) / std_err
        return float(norm.cdf(t_stat))

    @staticmethod
    def calculate_dsr(observed_best_sharpe: float, trial_count_n: int, 
                      average_correlation: float, skewness: float, 
                      kurtosis: float, n_periods: int) -> float:
        """
        Calculates Deflated Sharpe Ratio (DSR) to adjust for multiple testing bias.
        Formula scales down the significance of the best Sharpe based on:
        - Total number of trials N
        - Average correlation between trial returns
        """
        if trial_count_n <= 1:
            return StatisticalSuite.calculate_psr(observed_best_sharpe, skewness, kurtosis, n_periods, 0.0)
            
        # Expected max Sharpe ratio under the null hypothesis (randomness)
        # Using Euler-Mascheroni constant approximation for extreme value distribution
        em_constant = 0.5772156649
        
        # Adjust N for correlation
        effective_n = trial_count_n if average_correlation == 0 else (
            average_correlation + (1.0 - average_correlation) * trial_count_n
        )
        
        # Expected max Sharpe under Null
        expected_max_sr_null = np.sqrt(2.0 * np.log(max(effective_n, 1.001))) - (
            (np.log(np.log(max(effective_n, 1.001))) + em_constant) / (2.0 * np.sqrt(2.0 * np.log(max(effective_n, 1.001))))
        )
        
        # Scale expected max Sharpe back to annualized scale
        expected_max_annual_sr = expected_max_sr_null * np.sqrt(252.0 / n_periods)
        
        # Calculate Deflated Sharpe Ratio
        return StatisticalSuite.calculate_psr(observed_best_sharpe, skewness, kurtosis, n_periods, expected_max_annual_sr)

    @staticmethod
    def calculate_pbo_cscv(returns_matrix: pd.DataFrame, n_bins: int = 16) -> float:
        """
        Combinatorially Symmetric Cross-Validation (CSCV) to compute
        Probability of Backtest Overfitting (PBO).
        returns_matrix: DataFrame with shape (T, N) where each column represents a strategy's returns
        """
        t, n = returns_matrix.shape
        if n <= 1:
            return 0.0
            
        # Split returns into multi-period blocks
        block_size = max(t // n_bins, 1)
        blocks = [returns_matrix.iloc[i:i+block_size] for i in range(0, t, block_size)]
        actual_blocks = len(blocks)
        
        # Create combinatorially symmetric splits (S, S_prime)
        # For simple robust implementation, we generate 100 random splits to approximate CSCV
        overfit_count = 0
        iterations = 100
        
        # Average correlation matrix
        corr_matrix = returns_matrix.corr()
        avg_corr = (corr_matrix.sum().sum() - n) / (n * (n - 1)) if n > 1 else 0.0
        
        np.random.seed(42)
        for _ in range(iterations):
            # Split indices
            indices = np.random.choice([0, 1], size=actual_blocks, p=[0.5, 0.5])
            
            train_blocks = [blocks[i] for i in range(actual_blocks) if indices[i] == 0]
            test_blocks = [blocks[i] for i in range(actual_blocks) if indices[i] == 1]
            
            if len(train_blocks) == 0 or len(test_blocks) == 0:
                continue
                
            train_returns = pd.concat(train_blocks)
            test_returns = pd.concat(test_blocks)
            
            # Find the best performer in the training split
            train_sharpes = train_returns.mean() / (train_returns.std() + 1e-10)
            best_strategy = train_sharpes.idxmax()
            
            # See how it performs on the test split
            test_sharpes = test_returns.mean() / (test_returns.std() + 1e-10)
            best_test_strategy = test_sharpes.idxmax()
            
            # Rank of training champion in test split (normalized to [0, 1])
            test_ranks = test_sharpes.rank(pct=True)
            if test_ranks.loc[best_strategy] <= 0.5:
                overfit_count += 1
                
        return float(overfit_count / iterations)


class SignalEvaluator:
    """
    Calculates signal prediction metrics like Information Coefficient (IC)
    and quantile performance separation.
    """
    @staticmethod
    def calculate_information_coefficient(signals: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
        """
        Calculates Spearman rank correlation between signals at t and returns at t+1.
        """
        ic_series = []
        for col in signals.columns:
            if col in returns.columns:
                # Align signals with next-day returns
                sig = signals[col].iloc[:-1]
                ret = returns[col].shift(-1).iloc[:-1]
                
                # Check for nan values
                mask = sig.notna() & ret.notna()
                if mask.sum() > 5:
                    corr, _ = spearmanr(sig[mask], ret[mask])
                    ic_series.append(corr)
                else:
                    ic_series.append(0.0)
        return pd.Series(ic_series, index=signals.columns)

    @staticmethod
    def get_gross_to_net_waterfall(gross_return: float, slippage: float, 
                                   commissions: float, taxes: float) -> Dict[str, float]:
        """
        Generates structured data representing the gross-to-net return degradation.
        """
        net_return = gross_return - slippage - commissions - taxes
        return {
            "gross_return": gross_return,
            "slippage_loss": -slippage,
            "commission_cost": -commissions,
            "tax_cost": -taxes,
            "net_return": net_return
        }
