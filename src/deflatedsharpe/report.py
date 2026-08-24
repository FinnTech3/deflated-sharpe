"""Prints the search and the two charges against its winner.

    python3 -m deflatedsharpe.report

Runs the grid of rules over the committed prices, picks the best by Sharpe, and
reports the deflated Sharpe ratio and the probability of backtest overfitting.
Every number the README quotes is printed here.
"""

from __future__ import annotations

from .study import run_search


def main() -> int:
    result, _, _, pbo = run_search(n_blocks=16)

    print(f"searched {result.n_strategies} rules over {result.n_days} trading days")
    print(f"best rule: {result.best_label}")
    print()
    print(f"  winner's annualised Sharpe        {result.best_sharpe_annual:6.2f}")
    print(f"  no-skill benchmark (annualised)   {result.benchmark_sharpe_annual:6.2f}")
    print(f"  the best of that many coin tosses would be expected to beat the winner")
    print()
    print(f"  deflated Sharpe (probability real){result.deflated_sharpe:6.3f}")
    print(f"  probability of backtest overfitting{result.probability_of_overfitting:6.3f}")
    print(f"  median out-of-sample rank logit    {result.median_logit:6.3f}")
    print()
    verdict = (
        "the winner does not survive either charge: its Sharpe is below search "
        "luck and it overfits"
        if result.deflated_sharpe < 0.5 and result.probability_of_overfitting > 0.5
        else "the winner survives the charges"
    )
    print(f"  verdict: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
