# Latent Regime-Aware Market Prediction Using Stacked LSTM and Variational Autoencoder

## 1. Project Overview

This project implements a Latent Regime-Aware Market Prediction Framework that combines a Variational Autoencoder (VAE) with a Stacked Long Short-Term Memory (LSTM) network to classify stock market conditions.

The implementation uses historical Tesla (TSLA) stock market data and predicts three market regimes:

- Bull
- Bear
- Sideways

## 2. Methodology

The proposed framework follows these stages:

1. Data Collection: Retrieve daily historical TSLA stock data from Yahoo Finance.
2. Feature Engineering: Extract relevant market features, including OHLCV data, log returns, rolling volatility, RSI, and MACD.
3. Sequence Generation: Construct input sequences using 30 trading days of historical observations.
4. Latent Feature Learning: Use a Variational Autoencoder to learn a 16-dimensional latent representation.
5. Market Regime Prediction: Pass the latent representations through a two-layer stacked LSTM network.
6. Classification: Predict one of three market regimes: Bull, Bear, or Sideways.
7. Model Evaluation: Evaluate performance using accuracy, precision, recall, macro F1-score, and a confusion matrix.

## 3. Model Architecture

| Component | Configuration |
|:---|:---|
| Input Sequence Length | 30 trading days |
| VAE Latent Dimension | 16 |
| LSTM Architecture | 2 stacked layers |
| LSTM Units | 64 per layer |
| Output Layer | 3-class Softmax |
| Optimizer | Adam |
| Data Split | Chronological 70% / 15% / 15% |

The model combines VAE reconstruction loss, KL divergence, and classification cross-entropy for training.

## 4. Market Regime Classification

The implementation classifies market observations into three regimes:

- Bull: Positive returns with relatively low volatility.
- Bear: Negative returns with relatively high volatility.
- Sideways: Remaining market conditions.

The volatility threshold is estimated using the 70th percentile of rolling volatility from the training period.

## 5. Baseline Models

The proposed framework is evaluated alongside the following baseline models:

- ARIMA (1, 0, 1)
- Stacked LSTM without VAE

These baseline models provide a comparative evaluation of the proposed VAE–Stacked LSTM framework.

## 6. Technologies Used

The project uses the following technologies and libraries:

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Statsmodels
- Matplotlib
- Yahoo Finance (yfinance)

## 7. Running the Project

The implementation is provided as a Jupyter Notebook and can be executed using Google Colab.

### Steps to Execute

1. Open the project notebook in Google Colab.
2. Select a suitable runtime.
3. Execute the notebook cells sequentially.
4. The notebook performs data collection, preprocessing, model training, baseline evaluation, and result visualization.

Note: Required Python packages are installed through the notebook's setup cell.

## 8. Repository Structure

```
Market-Regime-Prediction/
│
├── Market_Regime_Collab_corrected(1).ipynb
├── MarketRegime_ICMSCI_submission_new (4).pdf
└── README.md
```

## 9. Future Enhancements

Potential future improvements include:

- Evaluation across multiple stocks and financial markets.
- Advanced market regime estimation techniques.
- Hyperparameter optimization.
- Adaptive market regime prediction.
- Portfolio optimization using predicted market regimes.

## 10. Research Contribution
This implementation explores the integration of Variational Autoencoders and stacked LSTM networks for latent representation learning and market regime classification.
