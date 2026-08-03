import pandas as pd

trades = pd.read_csv('data/historical_data.csv')
sentiment = pd.read_csv('data/fear_greed_index.csv')

trades['Date']=pd.to_datetime(trades['Timestamp IST']).dt.date
sentiment['Date']=pd.to_datetime(sentiment['Date']).dt.date

merged=trades.merge(sentiment,on='Date',how='left')

print(merged.groupby('Classification')['Closed PnL'].agg(['count','mean','sum']))
