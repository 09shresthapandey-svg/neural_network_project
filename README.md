# Can Neural Networks Forecast Tomorrow's Stock Move?

Neural Networks class project. Compares ANN, 1D-CNN and LSTM networks (Keras) with two simple reference guesses
(always-zero and majority direction) on five large U.S. stocks (AAPL, MSFT, JPM, XOM, JNJ), using a strict
time-ordered train / validation / test split and a simple back-test.

- `index.html`, `assets/app.js` - the project website (tabs: Introduction, Data & Prep, Analysis, Results, Conclusions, About Me)
- `code/pipeline.py` - download, cleaning, features, windows, scaling, split
- `code/models.py` - the three Keras architectures
- `code/run_all.py` - runs everything; writes `results/` and `data/`
- `code/make_static_figures.py` - intro illustration and architecture diagrams
- `data/raw`, `data/clean` - raw downloads and cleaned/feature files (created by run_all.py)
- `results/` - metrics.json, figures, test predictions (created by run_all.py)

Reproduce: `pip install tensorflow yfinance pandas numpy scikit-learn matplotlib seaborn && cd code && python run_all.py`

Data: Yahoo Finance via `yfinance`, for educational use. Not financial advice.
