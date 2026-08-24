# Design decisions

The questions an interviewer would ask, answered plainly.

## Why is a high backtested Sharpe not enough?

Because it is the maximum of a search, not a random draw. Try one strategy and
its Sharpe is an honest estimate of that strategy. Try a thousand and keep the
best, and the number you keep is the largest of a thousand noisy estimates, which
is large whether or not any strategy is good. The backtest reports that maximum
and calls it the strategy's Sharpe. The two tests here exist to put the count of
trials back into the number.

## Why the expected maximum for the deflation, rather than a multiple-testing correction?

Because the question is not "is any strategy significant" but "is the one I kept
better than the best I would have kept by luck". A Bonferroni-style correction
controls the chance of any false positive across the trials; the deflated Sharpe
instead computes the specific benchmark the winner has to beat, the expected best
Sharpe of a search this size under no skill, and asks the winner to clear it. That
benchmark is the expected maximum of N draws, which for the normal is well
approximated by the two-term expression the deflated Sharpe paper uses, and which
this rebuild checks against the known expected maximum of a million normals, about
4.75.

## Why does the winner come out worse than the benchmark here?

Because the grid is correlated. The expected-maximum benchmark assumes the trials
are independent, and a grid of overlapping moving-average windows is anything but:
neighbouring rules are almost the same rule. Correlated trials have a lower true
maximum than independent ones, so the independence benchmark of 0.80 overstates
the luck a little, and the winner's 0.75 is not quite as damned as the raw
comparison suggests. This is exactly why the probability of overfitting matters:
it assumes nothing about independence, and it condemns the winner anyway, at 75%.
When the two tests are stated together, the honest reading is the conservative
one, and it still says the winner is noise.

## Why contiguous blocks in the cross-validation, not random ones?

Because a block is meant to be a stretch of time. The whole problem the method
imitates is fitting a strategy on one period and trading it in another, so the
in-sample and out-of-sample halves have to be periods, not shuffled days.
Shuffling days would also leak: adjacent days are correlated, so a random split
would put near-copies of the same day on both sides and make the out-of-sample
test easier than the real one.

## Why every symmetric split rather than one train and test cut?

Because a single cut is itself a choice that can flatter or damn a strategy by
where the line falls. A strategy that happens to do well in the second half looks
great under a first-half-train, second-half-test split and terrible under the
reverse. Averaging over all the symmetric ways of choosing which half trains
removes that arbitrariness, which is the point of the combinatorial design.

## How is the fast overfitting estimator still exact?

A Sharpe ratio is a function of three sums over the returns: the count, the sum,
and the sum of squares. Those add across blocks, so the statistics of any union
of blocks are the sums of the blocks' statistics. Computing the three sums once
per block and adding them per split gives the identical Sharpe that recomputing
from the raw returns would, with none of the repeated work. A slow reference that
does recompute from the returns is kept, and a test asserts the two produce
identical logits, so the optimisation cannot silently drift from the definition.

## Why per-observation Sharpe internally, and annualised only at the end?

Because the tests are about the shape of a distribution, not about a calendar. The
probabilistic Sharpe ratio depends on the number of observations and the moments
of the returns, all of which are frequency-free. Annualising, multiplying by the
root of the trading days in a year, is a presentational scaling applied once at
the edge, so the frequency never has to be guessed inside the statistics.

## Why write the normal functions out to full precision?

Because the deflation reaches far into the tail. The expected maximum of a large
search evaluates the inverse normal at probabilities like one minus one over
several thousand, where a seven-digit approximation is wrong by enough to move the
benchmark and change the verdict. The cumulative normal is Hart's rational
approximation, good to about 1e-15, and the inverse is Acklam's with a Halley
refinement, and both are checked against known quantiles.

## What would falsify the finding?

If the winner's deflated Sharpe were near one and the probability of overfitting
near zero, the search would have found something real, and the claim that it did
not would be wrong. Neither holds. And the machinery itself is falsifiable: the
overfitting estimator is required, in a test, to report a high probability on
noise and a low one on planted skill, so a version that always said "overfit"
would fail as loudly as one that always said "fine".
