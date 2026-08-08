import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

df = pd.read_csv("2) Stock Prices Data Set (1).csv")

df["date"] = pd.to_datetime(df["date"])

stock = df[df["symbol"] == "AAPL"].copy()

stock = stock.sort_values("date")
stock = stock.drop_duplicates(subset="date")
stock = stock.set_index("date")

print(stock.head())
print(stock.info())
print(stock.describe())

plt.figure(figsize=(12, 6))
plt.plot(stock.index, stock["close"])
plt.title("AAPL Stock Closing Price")
plt.xlabel("Date")
plt.ylabel("Closing Price")
plt.grid()
plt.show()

stock["moving_average"] = stock["close"].rolling(window=30).mean()

plt.figure(figsize=(12, 6))
plt.plot(stock.index, stock["close"], label="Closing Price")
plt.plot(stock.index, stock["moving_average"], label="30-Day Moving Average")
plt.title("AAPL Closing Price and 30-Day Moving Average")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid()
plt.show()

daily_data = stock["close"].resample("D").mean()
daily_data = daily_data.interpolate()

decomposition = seasonal_decompose(
    daily_data,
    model="additive",
    period=30
)

decomposition.plot()
plt.show()