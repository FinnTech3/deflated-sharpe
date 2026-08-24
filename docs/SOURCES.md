# Sources

## Price data

Ten years of daily adjusted closing prices for four large, liquid names: SPY (the
S&P 500 tracker), AAPL, MSFT and KO. Adjusted closes fold in dividends and splits,
so a daily return computed from them is the total return an investor would have
earned.

- Retrieved from the public Yahoo Finance chart endpoint, the same data behind
  the `honest-backtest` project, and committed here as `src/deflatedsharpe/data/
  prices.json` so a fresh clone reproduces every number offline.
- 2,512 trading days per name, giving 2,511 daily returns.
- The four names are a convenience sample of liquid instruments, chosen so the
  strategies trade something real rather than a simulated series. The finding
  does not depend on which names they are, and the method applies unchanged to
  any returns matrix.

## Methods

Both tests are from the published literature and implemented here from the
formulas, not from any library.

- **Probabilistic and deflated Sharpe ratio.** Bailey and Lopez de Prado, "The
  Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and
  Non-Normality" (2014). The probabilistic Sharpe ratio and the expected maximum
  Sharpe of a search come from this and its companion work.
- **Probability of backtest overfitting.** Bailey, Borwein, Lopez de Prado and
  Zhu, "The Probability of Backtest Overfitting" (2015), which defines the
  combinatorially symmetric cross-validation used here.

## What the search is

A grid of ordinary trading rules, applied to each name and pooled: moving-average
crossovers over a range of fast and slow windows, and trend-following rules that
go long or short on the sign of a trailing return over a range of lookbacks.
Seven hundred and ninety-six rules in total. Every position is formed from prices
up to the prior close and earns the current day's return, so no rule sees the
future.

## Limitations

- **No trading costs.** The strategies are charged nothing to trade, which
  flatters them. That the winner fails the overfitting tests even before costs
  makes the point stronger, not weaker, and costs are the subject of the sibling
  project rather than this one.
- **A convenience sample of names.** Four stocks over one decade. The tests are
  general; the specific numbers are for this search.
- **The tests assume independent trials in one place.** The deflated Sharpe's
  expected maximum treats the trials as independent, while a grid of overlapping
  windows is correlated. Correlation reduces the effective number of independent
  trials, so the true benchmark is a little lower and the winner a little less
  damned than the headline; the probability of overfitting, which makes no such
  assumption, is the check that the verdict holds anyway. It does.

## Reproducibility

`src/deflatedsharpe/data/prices.json` is committed. A clean clone reproduces the
search, the metrics and the figures with no network access. The code is MIT.
