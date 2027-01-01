# 🌤️ AgentWeather
### 24-Hour Weather and Air Quality Forecasting System

AgentWeather is a weather and air quality forecasting project developed for Karachi, Pakistan. The system uses historical weather and air quality data to predict conditions for the next 24 hours.

The project brings together data collection, preprocessing, machine learning, automated forecasting, safety alerts, weather reporting, and drift monitoring in one workflow.

I built this project to explore how machine learning models and autonomous agents can work together in a practical forecasting application. The final results are presented through a Streamlit dashboard, where users can view forecasts, alerts, model information, and execution logs.

**Location:** Karachi, Pakistan  
**Coordinates:** 24.8607° N, 67.0011° E  
**Forecast horizon:** 24 hours  
**Time zone:** Pakistan Standard Time (PKT)

---

## 1. Project Overview

Weather conditions and air quality can change throughout the day. Having access to hourly forecasts can help people plan outdoor activities and understand potential environmental risks.

AgentWeather addresses this by collecting historical weather and air quality data, preparing it for machine learning, and generating hourly predictions for seven metrics.

The system also evaluates forecasted conditions against predefined thresholds and generates alerts for different population groups.

Rather than displaying predictions alone, the project includes a reporting and monitoring layer to make the results easier to understand.

### What does AgentWeather forecast?

The system generates predictions for the following seven metrics:

| Metric | Description | Unit |
|---|---|---|
| Temperature | Air temperature | °C |
| Relative Humidity | Amount of moisture in the air | % |
| Precipitation | Expected rainfall | mm |
| Wind Speed | Wind speed near the surface | km/h |
| Wind Direction | Direction from which wind blows | Degrees |
| UV Index | Ultraviolet radiation level | Index |
| US AQI | Air quality measurement | AQI |

Each metric is forecast hourly for the next 24 hours.

---

## 2. How the System Works

The project follows a pipeline that starts with historical data and ends with an interactive dashboard.

The main stages are:

1. **Data Collection:** Weather and air quality data are collected through Open-Meteo.
2. **Data Preprocessing:** Missing values are handled, timestamps are prepared, and additional time-based and lag features are created.
3. **Model Development:** Different forecasting approaches are evaluated to select a suitable model for each metric.
4. **Forecast Generation:** The selected models generate predictions for the next 24 hours.
5. **Alert Generation:** Forecasted values are checked against predefined safety thresholds.
6. **Weather Reporting:** A readable weather and air quality report is generated.
7. **Drift Monitoring:** Forecast distributions are compared with historical data to identify potential changes.
8. **Dashboard:** Forecasts, alerts, model results, and logs are displayed through Streamlit.

### System Architecture

```text
       Open-Meteo API
              |
              v
     Data Collection
              |
              v
    Data Preprocessing
              |
              v
     Feature Engineering
              |
              v
     Model Development
              |
              v
      Model Registry
              |
              v
    24-Hour Forecasting
              |
              v
       LangGraph
              |
       +------+------+
       |      |      |
       v      v      v
    Alerts  Report  Drift
       |      |      |
       +------+------+
              |
              v
      Streamlit Dashboard
```

---

## 3. Data Collection and Preprocessing

### Data Source

The project uses the Open-Meteo API to retrieve hourly weather and air quality information for Karachi.

The collected variables include temperature, humidity, precipitation, wind speed, wind direction, UV index, and air quality measurements.

Official data source:

- [Open-Meteo Weather API](https://open-meteo.com/en/docs)
- [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)

The collected data is stored locally and used for further processing.

### Data Preprocessing

Before training the forecasting models, the collected dataset goes through preprocessing.

This stage includes:

- Handling missing values.
- Converting and organizing timestamps.
- Extracting hour, day of week, and month.
- Creating lag features to retain information from previous observations.
- Calculating rolling averages to capture short-term trends.
- Preparing the final dataset for model development.

The processed dataset is saved as:

`data/processed_hourly.csv`

This dataset is used as historical input during forecasting and drift monitoring.

---

## 4. Model Development and Selection

Different forecasting approaches were evaluated to identify suitable models for individual weather and air quality metrics.

The project explored six model families:

| Model | Approach |
|---|---|
| Persistence | Uses the latest observation as the next prediction. |
| Seasonal Naive | Uses a previous seasonal observation. |
| Ridge Regression | Uses regularized linear regression. |
| Random Forest | Uses an ensemble of decision trees. |
| SARIMAX | Models time-series patterns and temporal relationships. |
| LSTM | Uses a recurrent neural network to learn sequential patterns. |

### Model Evaluation

Models were compared using rolling validation and forecasting error metrics.

The evaluation included:

- **MAE:** Mean Absolute Error.
- **RMSE:** Root Mean Squared Error.
- **R²:** Coefficient of Determination.

The best-performing model was selected separately for each forecasting target.

The selected models and their associated artifacts are maintained in the model registry.

Important project files:

- `models/registry_manifest.json`
- `reports/best_models.csv`

The manifest identifies which model artifact should be loaded for each target.

Model selection is performed separately from the regular forecasting workflow. The agents use the already trained model artifacts rather than retraining every model during each forecast run.

---

## 5. Multi-Agent Workflow

One of the main parts of AgentWeather is its four-agent workflow, implemented using LangGraph.

Each agent is responsible for a specific task. The workflow executes these tasks sequentially and records their execution details.

### Agent 1: Forecast Agent

The forecasting agent loads the selected model for each target and generates predictions for the next 24 hours.

It uses recursive forecasting, meaning that predictions from earlier forecast steps are incorporated into subsequent steps.

Output:

`reports/forecast_24h.json`

### Agent 2: Alert Agent

The alert agent evaluates the forecasted weather and air quality values against predefined safety thresholds.

Alerts are grouped into three categories:

- General Public
- Sensitive Groups
- Outdoor Workers

For example, elevated AQI values can trigger recommendations for sensitive groups, while extreme temperatures can trigger heat-related alerts for outdoor workers.

The system can also send alerts through a configured webhook.

Output:

`reports/alerts_24h.json`

### Agent 3: Report Agent

The reporting agent converts forecast statistics and alert summaries into a readable weather and air quality report.

It supports Groq LLM integration for generating a more natural-language report.

If a Groq API key is not configured or the request fails, the agent generates a report using a predefined template instead.

Outputs:

- `reports/weather_report_24h.md`
- `reports/weather_report_24h.json`

### Agent 4: Drift Agent

The drift agent monitors changes between historical data and forecasted values.

It calculates:

- Population Stability Index (PSI).
- Standardized mean shift (Z-shift).

Based on these measurements, the system assigns an overall status:

- OK
- WARNING
- DRIFT

This helps identify when forecast distributions differ significantly from historical patterns.

Output:

`reports/drift_report.json`

### Agent Execution Logging

The complete workflow execution is recorded, including:

- Execution ID.
- Agent name.
- Execution status.
- Execution duration.
- Output information.
- Overall drift status.

Log file:

`reports/agent_execution_log.json`

This makes it possible to inspect what happened during each workflow execution.

---

## 6. Streamlit Dashboard

The project includes a Streamlit dashboard that brings the generated results together in one interface.

The dashboard contains five main sections.

### Forecast

Displays the next 24 hours of weather and air quality forecasts.

Includes:
- Current/next-hour temperature.
- Humidity, wind, precipitation, and AQI statistics.
- Hourly forecast cards.
- Interactive 24-hour trend chart.
- Generated weather report.

### Agent Activity

Displays alerts generated by the alert agent.

Users can inspect alerts for the general public, sensitive groups, and outdoor workers.

### Exploratory Data Analysis (EDA)

Provides an overview of the historical dataset.

Includes:
- Metric selection.
- Mean, minimum, and maximum values.
- Missing value information.
- Historical trend charts.
- Correlation matrix.

### Models

Displays the selected forecasting model for each target, along with its evaluation metrics.

The information is loaded from `reports/best_models.csv`.

### Drift and Logs

Provides access to the generated execution and drift information.

Users can inspect the agent execution log, drift report, and other available report files.

---

## 7. Project Structure

The main project directories are organized as follows:

```text
AgentWeather/
│
├── .github/
│   └── workflows/
│       ├── daily.yml
│       └── hourly.yml
│
├── data/
│   └── processed_hourly.csv
│
├── models/
│   ├── registry_manifest.json
│   ├── precipitation/
│   ├── relative_humidity_2m/
│   ├── temperature_2m/
│   ├── us_aqi/
│   ├── uv_index/
│   ├── wind_direction_10m/
│   └── wind_speed_10m/
│
├── notebooks/
│
├── reports/
│   ├── best_models.csv
│   ├── forecast_24h.json
│   ├── alerts_24h.json
│   ├── weather_report_24h.md
│   ├── weather_report_24h.json
│   ├── drift_report.json
│   └── agent_execution_log.json
│
├── src/
│   ├── agents/
│   │   ├── forecast_agent.py
│   │   ├── alert_agent.py
│   │   ├── report_agent.py
│   │   ├── drift_agent.py
│   │   └── graph_workflow.py
│   │
│   ├── collect_data.py
│   ├── preprocess.py
│   └── ...
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

Some generated data and model artifacts are maintained locally and may not be included in Git because of `.gitignore`.

---

## 8. Getting Started

Follow these steps to run AgentWeather on your local machine.

### Prerequisites

Before starting, make sure you have:

- Python installed.
- Git installed.
- VS Code or another code editor.
- An internet connection for installing dependencies and retrieving data.

### Step 1: Clone the Repository

Open PowerShell or your terminal and run:

```powershell
git clone https://github.com/ayeshamansoor18/AgentWeather.git
```

Move into the project directory:

```powershell
cd AgentWeather
```

### Step 2: Create a Virtual Environment

Create an isolated Python environment for the project:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, use the following command for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### Step 3: Install Dependencies

Install the required Python packages:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This installs the libraries required for data processing, model inference, workflow orchestration, and dashboard execution.

### Step 4: Prepare the Required Files

Before running the agent workflow, make sure the following files are available:

```text
data/processed_hourly.csv
models/registry_manifest.json
models/
reports/
```

The model directory must also contain the trained artifacts referenced in `registry_manifest.json`.

These files are required because the forecasting agent loads the historical dataset and previously trained models to generate predictions.

If you are setting up the project from scratch, first run the relevant data collection, preprocessing, and model preparation steps from the source code.

### Step 5: Run the Agent Workflow

Once the required data and model artifacts are available, execute:

```powershell
python src/agents/graph_workflow.py
```

The workflow executes the following agents:

1. Forecast Agent
2. Alert Agent
3. Report Agent
4. Drift Agent

Each agent generates its respective output file under `reports/`.

A successful execution prints a message similar to:

```text
Workflow done | engine=langgraph | success=True | drift=...
Log -> .../reports/agent_execution_log.json
```

The workflow also supports sequential execution as a fallback if LangGraph cannot be initialized.

### Step 6: Run the Streamlit Dashboard

After the workflow has generated the forecast files, start the dashboard:

```powershell
streamlit run app.py
```

Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

Open this address in your browser to explore the AgentWeather dashboard.

**Note:** Run the agent workflow before launching the dashboard so that the required forecast and alert files are available.

---

## 9. Environment Variables and Optional Integrations

AgentWeather supports optional integrations through environment variables.

Create a `.env` file in the project root if you want to configure local integrations.

Example:

```env
GROQ_API_KEY=your_groq_api_key
HOPSWORKS_API_KEY=your_hopsworks_api_key
ALERT_WEBHOOK_URL=your_webhook_url
```

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Enables LLM-based weather report generation. |
| `HOPSWORKS_API_KEY` | Used for optional Hopsworks feature store and model registry integration. |
| `ALERT_WEBHOOK_URL` | Enables webhook-based alert delivery. |

These integrations are optional for the local forecasting workflow where the required data and model artifacts are already available.

Without a Groq key, the report agent uses its built-in fallback template.

Never commit your `.env` file or expose API keys in your GitHub repository.

---

## 10. Automated Execution with GitHub Actions

The project also includes GitHub Actions workflows for scheduled execution.

The workflow files are located in:

```text
.github/workflows/
```

### Daily Workflow

`daily.yml`

Configured for scheduled pipeline execution.

### Hourly Workflow

`hourly.yml`

Configured for more frequent forecast updates.

The workflows can install dependencies, execute the agent pipeline, and update generated outputs according to their configured steps.

To allow automated commits, check the repository settings:

1. Open your GitHub repository.
2. Navigate to **Settings**.
3. Select **Actions → General**.
4. Find **Workflow permissions**.
5. Enable **Read and write permissions** if the workflows need to push generated changes.

Any required API keys should be configured through GitHub Actions Secrets rather than hardcoded in workflow files.

---

## 11. Troubleshooting

A few common issues you may encounter while running the project:

| Issue | What to check |
|---|---|
| `ModuleNotFoundError` | Activate the virtual environment and install requirements again. |
| Missing `processed_hourly.csv` | Check that data collection and preprocessing have been completed. |
| Missing `registry_manifest.json` | Make sure the model registry has been generated and is available locally. |
| Model artifact not found | Check that all files referenced in the model manifest exist. |
| Dashboard cannot find forecast files | Run the agent workflow before starting Streamlit. |
| Groq report fallback | Check your `GROQ_API_KEY`; the fallback report is expected when the key is absent. |
| Webhook skipped | Configure `ALERT_WEBHOOK_URL` if you want external notifications. |
| GitHub Actions cannot push | Check repository workflow permissions. |

---

## 12. Technologies Used

The project uses the following tools and libraries:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Open-Meteo | Weather and air quality data |
| Pandas & NumPy | Data processing and numerical operations |
| Scikit-learn | Machine learning and model evaluation |
| Statsmodels | SARIMAX forecasting |
| PyTorch | LSTM model implementation |
| Hopsworks | Optional feature store and model registry integration |
| LangGraph | Agent workflow orchestration |
| Groq | Optional LLM-based report generation |
| Streamlit | Interactive dashboard |
| Altair | Data visualization |
| GitHub Actions | Scheduled workflow automation |

---

## 13. Future Improvements

Some areas that could be explored further include:

- Improving forecast accuracy through additional historical data.
- Evaluating models over longer validation periods.
- Adding more locations.
- Improving drift detection and monitoring.
- Adding more notification channels.
- Enhancing dashboard visualizations and user interaction.

---

## 14. Author

**Ayesha Mansoor**

Software Engineering Student | NED University of Engineering and Technology

GitHub: [@ayeshamansoor18](https://github.com/ayeshamansoor18)

---

*AgentWeather — Bringing weather forecasting, machine learning, and automated environmental monitoring together in one project.*
