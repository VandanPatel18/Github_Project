import pandas as pd
import matplotlib.pyplot as plt

trades=pd.read_csv('data/historical_data.csv')
sentiment=pd.read_csv('data/fear_greed_index.csv')

trades['Date']=pd.to_datetime(trades['Timestamp IST']).dt.date
sentiment['Date']=pd.to_datetime(sentiment['Date']).dt.date

merged=trades.merge(sentiment,on='Date',how='left')

summary=merged.groupby('Classification')['Closed PnL'].agg(['count','mean','sum'])
print(summary)

summary['mean'].plot(kind='bar',title='Average PnL by Sentiment')
plt.tight_layout()
plt.show()
