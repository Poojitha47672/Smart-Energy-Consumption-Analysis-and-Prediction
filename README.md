# Smart Energy Consumption Analysis & Prediction System

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13.0-orange)
![Flask](https://img.shields.io/badge/Flask-3.0-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

An end-to-end machine learning system for household energy consumption monitoring, analysis, and forecasting using LSTM neural networks. This project provides device-level insights, AI-powered predictions, and personalized energy-saving recommendations through an interactive web dashboard.

![Dashboard Preview](docs/dashboard_preview.png)

## 📋 Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Dataset](#dataset)
- [Development Workflow](#development-workflow)
- [API Documentation](#api-documentation)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## ✨ Features

### Core Functionality
- **Real-time Monitoring**: Track household energy consumption at hourly, daily, and monthly granularity
- **Device-Level Tracking**: Monitor individual appliances (Kitchen, Laundry, HVAC)
- **AI-Powered Predictions**: LSTM neural network forecasts next-hour consumption with 90%+ accuracy
- **Smart Recommendations**: Personalized energy-saving tips based on usage patterns
- **Interactive Dashboards**: Visualize consumption trends with Chart.js
- **RESTful API**: Access data programmatically

### Machine Learning Pipeline
- Data preprocessing and cleaning (2M+ records)
- Advanced feature engineering (80+ features)
- Multiple model comparison (Linear Regression vs LSTM)
- Time series forecasting with LSTM
- Model evaluation and integration

## 🛠️ Tech Stack

### Backend
- **Python 3.11** - Core programming language
- **Flask 3.0** - Web framework
- **TensorFlow 2.13** - Deep learning framework
- **Scikit-learn 1.6** - Machine learning utilities
- **Pandas & NumPy** - Data manipulation

### Frontend
- **HTML5/CSS3** - Structure and styling
- **JavaScript** - Interactive functionality
- **Chart.js 3.9** - Data visualization
- **Font Awesome 6.4** - Icons

### Data Science
- **LSTM Neural Networks** - Time series forecasting
- **MinMaxScaler** - Feature normalization
- **Feature Engineering** - Lag, rolling, EMA features
- **Matplotlib & Seaborn** - Analysis visualization

## 📁 Project Structure

```
SmartEnergyML/
│
├── data/
│   ├── processed/
│   │   ├── data_features_engineered.csv    # 78 engineered features
│   │   ├── data_hourly.csv                 # Hourly aggregated data
│   │   ├── lstm_model_new.keras            # Trained LSTM model
│   │   ├── lstm_feature_scaler.pkl         # Feature scaler
│   │   ├── lstm_target_scaler.pkl          # Target scaler
│   │   └── lstm_selected_features.txt      # Feature list (29 features)
│   └── raw/                                # Original UCI dataset
│
├── notebooks/
│   ├── 01_Data_Collection_and_preprocessing.ipynb
│   ├── 02_module03_feature_engineering.ipynb
│   ├── 02_module04_baseline_linear_regression_model.ipynb
│   ├── 03_module05_lstm_model_development.ipynb
│   ├── 03_module06_model_evaluation_and_integration.ipynb
│   └── 04_module7_dashboard_visualization.ipynb
│
├── templates/
│   ├── base.html                           # Base template
│   ├── index.html                          # Homepage
│   ├── dashboard.html                      # Analytics dashboard
│   ├── predict.html                        # Prediction interface
│   ├── suggestions.html                    # Energy tips
│   └── about.html                          # About page
│
├── static/
│   ├── css/
│   │   └── style.css                       # Main stylesheet
│   └── js/
│       └── main.js                         # JavaScript utilities
│
├── app.py                                  # Flask application
├── flask_prediction.py                     # Prediction logic
├── dashboard_data.json                     # Dashboard statistics
├── requirements.txt                        # Python dependencies
└── README.md                               # This file
```

## 🚀 Installation

### Prerequisites
- Python 3.11.x
- pip package manager
- Git

### Step 1: Clone the Repository
```bash
git clone https://github.com/Poojitha47672/Smart-Energy-Consumption-Analysis-and-Prediction.git
cd SmartEnergyML
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation
```bash
python -c "import tensorflow as tf; print(f'TensorFlow: {tf.__version__}')"
python -c "import flask; print(f'Flask: {flask.__version__}')"
```

## 💻 Usage

### Running the Web Application

```bash
python app.py
```

The application will be available at:
- **Homepage**: http://localhost:5000
- **Dashboard**: http://localhost:5000/dashboard
- **Predictions**: http://localhost:5000/predict
- **Energy Tips**: http://localhost:5000/suggestions

### Making Predictions

1. Navigate to http://localhost:5000/predict
2. Click "Predict Next Hour Consumption"
3. View the LSTM prediction results

### Using the API

#### Get Statistics
```bash
curl http://localhost:5000/api/stats
```

#### Get Hourly Data
```bash
curl http://localhost:5000/api/hourly/24
```

#### Get Daily Data
```bash
curl http://localhost:5000/api/daily/30
```

## 📊 Model Performance

### LSTM Neural Network (Primary Model)
- **Architecture**: 2 LSTM layers (64, 32 units) + 2 Dense layers (16, 1)
- **Input**: 24 timesteps × 29 features
- **Metrics**:
  - R² Score: ~90-95%
  - MAE: ~0.10-0.20 kW
  - RMSE: ~0.15-0.30 kW

### Linear Regression (Baseline)
- **Metrics**:
  - R² Score: ~85-90%
  - MAE: ~0.15-0.25 kW

### Key Features Used (29 total)
- **Lag Features**: 1h, 2h, 3h, 6h, 12h, 24h, 48h, 168h
- **Rolling Statistics**: Mean (6h, 24h, 168h), Std (24h)
- **Time Features**: Hour, day of week, month, season
- **Cyclical Encoding**: Hour sin/cos, month sin/cos
- **Device Features**: Sub-metering lag features
- **Derived**: Diff, EMA, momentum

## 📚 Dataset

### Source
- **UCI Machine Learning Repository**
- **Dataset**: Individual Household Electric Power Consumption
- **Link**: https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption

### Statistics
- **Records**: 2,075,259 measurements
- **Time Period**: December 2006 - November 2010 (47 months)
- **Granularity**: Minute-level readings (aggregated to hourly)
- **Features**:
  - `Global_active_power`: Total active power (kW)
  - `Sub_metering_1`: Kitchen appliances (Wh)
  - `Sub_metering_2`: Laundry appliances (Wh)
  - `Sub_metering_3`: HVAC systems (Wh)

## 🔄 Development Workflow

### Module 1: Data Collection & Preprocessing
```bash
jupyter notebook notebooks/01_Data_Collection_and_preprocessing.ipynb
```
- Load raw data
- Handle missing values
- Create train/validation/test splits (70/15/15)
- Aggregate minute-level to hourly data

### Module 2: Feature Engineering
```bash
jupyter notebook notebooks/02_module03_feature_engineering.ipynb
```
- Create 80+ engineered features
- Lag features, rolling statistics, cyclical encoding
- Save feature catalog

### Module 3: Model Development
```bash
jupyter notebook notebooks/03_module05_lstm_model_development.ipynb
```
- Build LSTM architecture
- Train with early stopping
- Save model and scalers

### Module 4: Evaluation & Integration
```bash
jupyter notebook notebooks/03_module06_model_evaluation_and_integration.ipynb
```
- Compare models
- Generate predictions
- Create comparison summary

### Module 5: Dashboard & Deployment
```bash
jupyter notebook notebooks/04_module7_dashboard_visualization.ipynb
```
- Create visualizations
- Generate dashboard data
- Build Flask web app

## 🔌 API Documentation

### Endpoints

#### GET /
Homepage with quick statistics

#### GET /dashboard
Interactive analytics dashboard

#### GET /predict
Prediction interface

#### POST /predict
Make a prediction
- **Response**:
```json
{
  "success": true,
  "prediction": 0.925,
  "current_power": 0.935,
  "change": -0.01,
  "change_percent": -1.07,
  "method": "lstm",
  "timestamp": "2026-02-20T19:23:40.386965"
}
```

#### GET /api/stats
Get current statistics
- **Response**:
```json
{
  "average_power": 1.08,
  "max_power": 4.84,
  "min_power": 0.12,
  "peak_hour": 20,
  "off_peak_hour": 4
}
```

#### GET /api/hourly/<hours>
Get hourly data for last N hours

#### GET /api/daily/<days>
Get daily data for last N days

## 🐛 Troubleshooting

### Model Loading Issues

**Problem**: `Error when deserializing class 'InputLayer'`

**Solution**: 
```bash
# Use TensorFlow 2.13
pip install tensorflow==2.13.0
```

### Prediction Returns 0.00

**Causes**:
1. Wrong data file being loaded
2. Feature mismatch
3. Scaler version mismatch

**Solution**:
- Ensure `app.py` calls `predict_simple()`
- Verify `data_features_engineered.csv` exists
- Check sklearn version matches (1.6.1)

### Dependencies Conflict

**Problem**: numpy version incompatibility

**Solution**:
```bash
pip install numpy==1.24.3 scikit-learn==1.6.1
```

### Common Issues

| Issue | Solution |
|-------|----------|
| Port 5000 in use | Change port: `app.run(port=5001)` |
| Template not found | Check templates folder structure |
| Model file not found | Verify model path in flask_prediction.py |
| Feature mismatch | Run feature engineering notebook |

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Development Setup
```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Format code
black .
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- **Battula Poojitha** - https://github.com/Poojitha47672

## 🙏 Acknowledgments

- UCI Machine Learning Repository for the dataset
- TensorFlow/Keras team for the deep learning framework
- Flask team for the web framework

## 📧 Contact

- **Email**: poojithabattula44@example.com
- **Project Link**: https://github.com/Poojitha47672/SmartEnergyML
- **LinkedIn**: http://www.linkedin.com/in/poojitha-battula-a8b06a2a8
## 🔮 Future Enhancements

- [ ] Real-time data ingestion from IoT devices
- [ ] Mobile app (iOS/Android)
- [ ] Multi-household comparison
- [ ] Cost estimation based on electricity rates
- [ ] Integration with smart home platforms
- [ ] Anomaly detection for unusual consumption
- [ ] Weather data integration
- [ ] Advanced visualization with D3.js
- [ ] User authentication and multi-user support
- [ ] Docker containerization
- [ ] Cloud deployment (AWS/Azure/GCP)

