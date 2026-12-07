import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import coint
import statsmodels.api as sm
import matplotlib.dates as mdates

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



log_training_period_prices = np.log(training_period_prices[bank_stocks])
log_testing_period_prices = np.log(testing_period_prices[bank_stocks])

log_training_period_returns = np.log(training_period_prices[bank_stocks]/training_period_prices[bank_stocks].shift(1))
log_training_period_returns = log_training_period_returns.dropna()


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
# np.fill_diagonal(pvalue_matrix.values, 0)
# print(pvalue_matrix)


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
# print(best_pairs)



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


