# Pair-Trading-Strategy
A pairs trading strategy is a market-neutral, mean-reversion approach where you simultaneously buy one asset and short-sell a related asset. In this strategy, you identify two stocks that are strongly correlated and cointegrated with each other. Next, you calculate the historical spread between their prices and use its Z-score to trigger entry and exit signals whenever the spread diverges significantly from its mean and subsequently reverts
## Process to identify stocks that are moving together:
### 1. Import the data
To import stock data, use the `yfinance` library. First, define the ticker symbols for your chosen stocks, then extract their adjusted closing prices. Here I have used adjusted close prices because adjusted close prices are not distorted by corporate actions like stock splits, bonus issues, or dividends. Finally, split the dataset into two distinct segments: a training period for model development and a testing period for performance evaluation. I have used the top 10 Indian bank stocks for this analysis; the corresponding implementation code is provided below:
```python
import yfinance as yf
import numpy as np
import pandas as pd

bank_stocks = [
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "AXISBANK.NS",
    "KOTAKBANK.NS",
    "BANKBARODA.NS",
    "CANBK.NS",
    "PNB.NS",
    "UNIONBANK.NS",
    "INDIANB.NS"
]

adjusted_close_price = yf.download(
    bank_stocks,
    start = "2020-01-01",
    end = "2025-12-31",
    progress=False,
    auto_adjust=True
)["Close"]

adjusted_close_price = adjusted_close_price.dropna()

training_period_prices = adjusted_close_price.loc["2020" : "2024"]
testing_period_prices = adjusted_close_price.loc ["2025" : "2025"]
```

### 2. Calculation of log daily prices and log daily returns:
Convert the adjusted closing prices into log prices. This transformation is preferred because it measures relative percentage changes rather than raw currency fluctuations, which helps stabilize statistical variance over time and for the log return use `$log_returns = \ln[P_t/P_{t-1}]$`.
```python
import numpy as np
import pandas as pd

log_training_period_prices = np.log(training_period_prices[bank_stocks])
log_testing_period_prices = np.log(testing_period_prices[bank_stocks])

log_training_period_returns = np.log(training_period_prices[bank_stocks]/training_period_prices[bank_stocks].shift(1))
log_training_period_returns = log_training_period_returns.dropna()
```

### 3. Calculation of Correlation:
Correlation is the statistical measure of how closely two stock's log daily returns move together over the same period-ranging form -1 (move in opposite direction) to +1 (move in same direction), with 0 meaning no linear movement relationship. For pair trading, you have to choose the highly positive correlated stocks (Correlation > 0.70). The code below generates the correlation matrix and plots it as a heatmap to visualize the correlation between the stocks.

```python
import matplotlib.pyplot as plt
import seaborn as sns

correlation_matrix = log_training_period_returns.corr()
print(correlation_matrix)

plt.figure(figsize = (16,8))
sns.heatmap(correlation_matrix,
            cmap="RdYlGn",
            linewidths=1,
            annot=True,
            fmt="0.3f",
            mask=np.tril(np.ones_like(correlation_matrix,dtype=bool)),
            linecolor="black"
        )
plt.title("Correlation  between stocks of Indian bank from 2020 to 2024")
plt.tight_layout()
plt.show()
```
<img width="1536" height="850" alt="correlation" src="https://github.com/user-attachments/assets/b4a5e4f4-5a32-4a82-a2cc-08b0ee134b27" />

### 4. Cointegration Test
A cointegration test checks whether two non-stationary stock price (or log-price) series move together in the long run such that their **spread** is stationary and mean-reverting. Unlike correlation—which measures co-movement of short-term returns—cointegration tests whether deviations from the long-run relationship tend to revert to a mean (commonly looking for a **p-value less than 0.05** in the Engle-Granger test). The below code give you the p-value matrix and heatmap to visualize the p-value between the stocks.

```python
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import coint

n = len(bank_stocks)
pvalue_matrix = pd.DataFrame(
    np.nan,
    index=bank_stocks,
    columns=bank_stocks
)

for i in range(n):
    for j in range(i+1,n):
            
        s1 = log_training_period_prices.iloc[: , i]
        s2 = log_training_period_prices.iloc[: , j]

        _ , pvalue , _ = coint(s1, s2)

        pvalue_matrix.iloc[i , j] =  pvalue
        pvalue_matrix.iloc[j , i] = pvalue
print(pvalue_matrix)


plt.figure(figsize = (16,8))
sns.heatmap(pvalue_matrix,
            cmap="RdYlGn_r",
            linewidths=1,
            annot=True,
            fmt="0.3f",
            mask= np.tril(np.ones_like(pvalue_matrix,dtype=bool)),
            linecolor="black"
        )
plt.title("P value between stocks of Indian bank from 2020 to 2024")
plt.tight_layout()
plt.show()
```
<img width="1536" height="850" alt="p value" src="https://github.com/user-attachments/assets/40d8c350-b53e-445c-9599-4bdcb9c9fff9" />

### 5. Finding best pairs
Using the previously calculated correlation matrix and p-value matrix, we filter the high-potential trading pairs by apply the correlation grater than and equal to 0.70 and p-value less than and equal to 0.05. This help to identify pairs that exhibit both strong co-movement and a reliable mean-reverting relationship, which is essential for the pair trading strategy. The below code help you to filter the pairs.

```python
mask = np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
pairs_df = pd.DataFrame({
    'Stock1': correlation_matrix.index[np.where(mask)[0]],
    'Stock2': correlation_matrix.columns[np.where(mask)[1]],
    'Correlation': correlation_matrix.values[mask],
    'P_value': pvalue_matrix.values[mask]
})

best_pairs = pairs_df[
    (pairs_df['Correlation'] >= 0.7) &
    (pairs_df['P_value'] <= 0.05)
]
print(best_pairs)
```

## Process for the taking long and short position 
### 1. Calculation of spread and Z-score:
Based on the heatmap, `ICICIBANK and AXISBANK` meet both the correlation and p-value criteria. The correlation and p-value between them are  `0.756924` and `0.045643` respectively, indicating a strong, statistically significant cointegration relationship suitable for a pair trading strategy. So I can use these two stocks for spread calculation. `Spread = log_price_ICICIBANK - beta * log_price_AXISBANK`. To implement the strategy, we calculate the spread using training period, which is used to determine the mean and standard deviation and, the testing period. The hedge ratio (beta) is determine by performing a linear regression on the training price data for the best pairs. The below code give you the z value graph.
```python
import statsmodels.api as sm
import matplotlib.dates as mdates

y = log_training_period_prices["ICICIBANK.NS"]
x = log_training_period_prices["AXISBANK.NS"]

x = sm.add_constant(x)

model = sm.OLS(y,x).fit()

training_period_alpha = model.params.iloc[0] 
training_spread_beta = model.params.iloc[1]
training_spread = model.resid


spread_test =  log_testing_period_prices["ICICIBANK.NS"] - training_period_alpha - training_spread_beta * log_testing_period_prices["AXISBANK.NS"]
    
training_spread_mean = training_spread.mean()
training_spread_std = training_spread.std()
zscore =( spread_test - training_spread_mean)/training_spread_std

plt.figure(figsize = (16,8))
plt.plot(zscore, label = "Z value")
plt.axhline(2, linestyle="--")
plt.axhline(-2, linestyle="--")

plt.axhline(0.5, linestyle=":")
plt.axhline(-0.5, linestyle=":")

plt.axhline(0)

ax = plt.gca()

# Show exact date
ax.xaxis.set_major_formatter(
    mdates.DateFormatter('%d-%m-%Y')
)

plt.xticks(rotation=45)

plt.title("Z score of spread: ICICIBANK vs AXISBANK (2025)")
plt.xlabel("Date")
plt.ylabel("Z value")
plt.show()
```
<img width="1536" height="850" alt="Z-value" src="https://github.com/user-attachments/assets/a184c19f-b83c-48f0-aade-254a29d3847d" />

### 2. Generating trade entry and exit signals:
The trading signals are generated based on the Z-score of the spread. We maintain a neutral position when the Z-score remain between -2 to 2.

- **Entry Signals:**
  - When the Z-score is greater than and equal to 2, we enter a long position for AXISBANK (x) and a short position for ICICIBANK (y).
  - When the Z-score is less than and equal to -2, we enter a long position for ICICIBANK (y) and a short position for AXISBANK (X).

- **Exit Signals:**
  -We close the both position when the Z-score is return to the range between -0.5 and 0.5.

### 3. Stop loss signals:
When the Z-value is goes above the 3.5 and below the -3.5 then we close the both position.

