# deflated-sharpe

A backtest reports one number more than any other: the Sharpe ratio. It is
almost always computed on the strategy that was kept, out of the many that were
tried, and that one fact is enough to make it untrustworthy. This charges a
backtest for the search that produced it, with the two tools built for the job:
the deflated Sharpe ratio and the probability of backtest overfitting.

**I searched 796 ordinary trading rules across four stocks over ten years and
kept the best. Its annualised Sharpe is 0.75. The best of 796 rules with no skill
at all would be expected to score 0.80. The winner is worse than luck, its
deflated Sharpe is 0.43, and on three quarters of the ways of splitting the
history it ranks below the median out of sample.**

![The winner of the search is worse than luck](docs/figures/sharpe-distribution-light.svg)

This is the sequel to [honest-backtest](https://github.com/FinnTech3/honest-backtest).
That project charged a strategy for what a real trade would cost. This one charges
it for the fact that it won a search.

## The charge the Sharpe ratio never pays

A Sharpe ratio from a finite track record is a noisy estimate. Run a hundred
strategies with no edge whatever and the best of them will have a high Sharpe by
chance alone, the same way the tallest of a hundred people is tall without anyone
being a giant. The more rules you try, the higher that lucky maximum climbs. A
backtest that quotes the winner's Sharpe without saying how many rules it beat is
quoting the height of the tallest person and calling it the height of the
species.

The **deflated Sharpe ratio** (Bailey and Lopez de Prado) pays the charge. It
computes the Sharpe you should expect as the best of N trials under no skill,
using the spread of Sharpes across the trials and the number of trials, and asks
whether the observed winner clears it. Here the winner does not: its Sharpe of
0.75 sits below the 0.80 that the search alone would produce, so the deflated
Sharpe, the probability the winner is real, is 0.43. A coin toss would do better.

## The charge on the whole procedure

The deflated Sharpe judges the chosen strategy. The **probability of backtest
overfitting** (Bailey, Borwein, Lopez de Prado and Zhu) judges the act of
choosing. Split the ten years into sixteen blocks, and for every one of the
twelve thousand-odd ways of using half the blocks to pick a winner and the other
half to test it, ask where the in-sample winner lands out of sample. If it
usually lands in the bottom half, the selection procedure is overfitting.

![Most splits rank the winner below the median](docs/figures/overfitting-logits-light.svg)

It usually does. On 75% of the splits the in-sample best is below the
out-of-sample median. The picture that makes it concrete is the winner's own
Sharpe, in sample against out of sample:

![Good in sample says nothing about out of sample](docs/figures/in-vs-out-light.svg)

In sample the selected rule always looks strong, because it was selected for
looking strong. Out of sample it is below zero on nearly half the splits. The
in-sample Sharpe carries almost no information about the out-of-sample one, which
is the definition of a backtest that has learned the noise.

## Verify before you interpret

Neither number means anything unless the machinery is right, so both are checked
against cases whose answer is known before either is turned on the search.

- The **probabilistic Sharpe ratio** reduces to its Gaussian closed form, the
  normal tail of the Sharpe scaled by the track length, and the tests hold it to
  that to twelve decimals.
- The **expected maximum** Sharpe of a search grows with the number of trials and
  matches the known expected maximum of many standard normals, about 4.75 for a
  million.
- The **deflated Sharpe** is exactly one half when the observed Sharpe equals the
  search-luck benchmark, the coin toss it should be.
- The **overfitting estimator** returns a high probability on pure noise and a
  low one on a planted skilled strategy. That it separates the two is the check
  that it measures anything, and it is a test that fails if the separation ever
  breaks.

The fast overfitting estimator, which aggregates per-block moments rather than
recomputing every Sharpe on every split, is checked against a slow reference that
does recompute from the raw returns: the two agree exactly, so the optimisation
never buys speed with correctness.

## The finding

The single most-quoted number in quantitative trading, the backtested Sharpe
ratio, is worthless without the count of how many strategies were tried to find
it, and that count is almost never reported. On real data, an ordinary search
produces a winner that looks like a real strategy and is not: worse than luck
once deflated, and overfit three times out of four. The tools to catch this have
existed for a decade. This shows them catching it.

## What this is and is not

- **It is** a dependency-free implementation of the deflated Sharpe ratio and the
  probability of backtest overfitting, verified against known cases, applied to a
  real search.
- **It is not** a claim that these four stocks have no tradeable signal. It is a
  claim that this search does not find one, and that its winner's backtest would
  have fooled anyone reading only the Sharpe.
- **It is not** a trading system. It is the opposite: a way to tell when you do
  not have one.

## Running it

Python 3.11 or later, nothing installed.

```sh
PYTHONPATH=src python3 -m deflatedsharpe.report   # the search and the two charges
PYTHONPATH=src python3 scripts/make_figures.py    # regenerate the figures
PYTHONPATH=src python3 -m pytest                   # the tests, with the can-fail twins
```

The prices are committed, so a fresh clone reproduces every number offline.

## Further reading

- `docs/DESIGN-DECISIONS.md`: why the deflation uses the expected maximum, why
  the blocks are contiguous, and how the fast estimator stays exact.
- `docs/SOURCES.md`: the price data, the method papers, and the limitations.

MIT licensed.
