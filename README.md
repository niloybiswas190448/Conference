# Urban Travel Behaviour in Khulna City — Structural Equation Modelling

Analysis code and anonymised survey data for the conference paper:

> Biswas, N., Gazi, B., & Ferdaus, M. R. (2025). Analyzing and predicting urban travel behavior using Structural Equation Modeling: a case study of Khulna City. *ICCEI 2025*.

## Data

`Travel_Behavior_22 batch.csv` — 310 household travel surveys from Khulna City: household composition and socio-economic characteristics, vehicle ownership, and work and school trips (mode, cost, travel time, distance). Street addresses and holding numbers have been removed; households are identified only by ward.

## Method

Structural equation modelling (SEM) with [`semopy`](https://semopy.com/) linking socio-economic factors, vehicle ownership and trip characteristics, with model fit statistics and a path diagram.

## Files

| File | Purpose |
|---|---|
| `travel_behavior_analysis.py` | Main analysis script (Google Colab compatible) |
| `Urban_Travel_Behavior_SEM_Analysis.ipynb` | SEM analysis notebook |
| `urban_travel_analysis.ipynb` | Exploratory analysis notebook |

## Run

```bash
pip install semopy graphviz pandas numpy matplotlib seaborn scipy scikit-learn
python travel_behavior_analysis.py
```

The script uses notebook-style `!pip install` lines, so it runs as-is in Google Colab or Jupyter; drop those lines to run it with plain Python.

## License

Code under [MIT](LICENSE). Please cite the paper above if you use the data.
