# Pair-Trading-Strategy
A pairs trading strategy is a market-neutral, mean-reversion approach where you simultaneously buy one asset and short-sell a related asset. In this strategy, you identify two stocks that are strongly correlated and cointegrated with each other. Next, you calculate the historical spread between their prices and use its Z-score to trigger entry and exit signals whenever the spread diverges significantly from its mean and subsequently reverts
## Process to identify stocks that are moving together:
### 1. Calculate the correlation between stocks:
For correlation, first calculate the log return using `log_return = log(P_t / P_{t-1})` in python, and then find the correlation of the stocks using `correlation_matrix = log_returns.corr()`.
```python
import numpy as np
import pandas as pd

log_returns = np.log(train[bank_stocks]/train[bank_stocks].shift(1))
log_returns = log_returns.dropna()
correlation_matrix = log_returns.corr().
