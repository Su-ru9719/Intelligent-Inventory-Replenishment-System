# Inventory IQ
## Intelligent Inventory & Replenishment Decision System

### 1. Project Overview

Inventory IQ is a decision support system that brings together machine learning, inventory management and operational analytics to improve supply chain decision making.

The project is about using historical sales data to forecast demand, manage stock levels, spot operational risks and recommend replenishment quantities.

Rather than just looking at the accuracy of the machine learning, the project is about how improvements in the technology can impact the overall performance of the operation.

### 2. Business Objective

Organisations have to strike a balance between product availability, inventory investment, customer satisfaction and procurement efficiency.

Excess inventory increases your storage requirements and ties up working capital. Insufficient inventory on the other hand can lead to stockouts and lost sales.

This project looks at how data driven decision making can help organisations to deal with these issues whilst still supporting the manager's judgement.

### 3. Project Methodology

**Data Preparation**

The project looks at 913,000 historical sales records across 10 stores and 50 products over a five year period. The data has been inspected, validated and tidied up for analysis.

**Exploratory Data Analysis**

Historical sales, seasonal variations and store and product specific demand variations are all looked at to understand customer demand behaviour.

**Demand Forecasting**

Conventional forecasting methods (moving averages, Seasonal Naive) are compared against a Random Forest regression model.

**Inventory and Replenishment Management**

Demand estimates are turned into operational recommendations via safety stock, supplier lead time, reorder points, inventory coverage and replenishment quantities.

**Operational Simulation**

A historical simulation looks at the impact of different forecasting methods on inventory availability, demand met, stockouts and the level of procurement required under standard replenishment rules.

### 4. Project Results

The Random Forest model achieved a MAE of 7.07 units which is around a 20% reduction in forecasting error over the best of the conventional forecasting methods.

The operational simulation demonstrated the following results:

- 60.85% reduction in lost sales.
- 52.24% fewer cumulative stockout days.
- 11.44% reduction in average inventory.
- 99.91% demand fill rate.
- 8.22% increase in purchase order frequency.

The increase in purchase orders is a clear indicator of an important operational trade-off. Improved inventory efficiency may increase procurement administration requirements.

These figures are based on simulated inventory and do not represent actual commercial savings.

### 5. Interactive Dashboard

Inventory IQ provides a management-oriented dashboard consisting of six analytical workspaces:

- Executive Overview
- Demand Forecasting
- Inventory Intelligence
- Replenishment Centre
- Policy Performance
- About the System

The dashboard allows you to track KPIs, spot inventory risk, compare forecast methodologies and get access to replenishment recommendations.

### 6. Business and Industrial Relevance

The project is a simulation-based demonstration of the application of data analytics, machine learning and systems thinking across the full range of SCM activities (supply chain management), procurement, inventory optimisation, warehouse management and retail.

The system could be integrated with an ERP platform (e.g. SAP S/4HANA) to support procurement planning and inventory related decisions with the appropriate level of human oversight.

Such integration is still a proposed future application.

### 7. Technologies Used

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Plotly, Streamlit and Joblib.

### 8. Dataset

The project makes use of the Store Item Demand Forecasting Challenge dataset which is available on Kaggle.

https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data

Raw datasets, processed datasets, trained models and generated reports are all excluded from this repository.

### 9. Local Execution

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
pip install -r requirements.txt
```

Create the required directories:

```powershell
New-Item -ItemType Directory -Force -Path data/raw, data/processed, reports, models
```

Just download the dataset directly from Kaggle (subject to their terms of use) and put train.csv into data/raw/.

Execute the project files in the following order:

```powershell
python src/inspect_data.py
python src/clean_data.py
python src/eda.py
python src/forecast.py
python src/forecast_all.py
python src/inventory.py
python src/simulation.py
```

Close any matplotlib chart windows to allow the execution to carry on.

Launch the dashboard:

```powershell
python -m streamlit run dashboard/app.py
```

### 10. Assumptions and Limitations

Historical sales are used as a proxy for customer demand. Inventory levels and supplier lead times are simulated (with a fixed seven day lead time).

The forecast evaluation makes use of historical one day ahead forecasts and the evaluation period is also used for the model comparison.

The inventory assessment uses statistical safety stock, the operational simulation uses a standard two day demand buffer and unfulfilled demand is treated as lost sales.

Financial costs and supplier constraints are not modelled so the results simply show the potential for operational improvement rather than any actual financial benefit.

### 11. Future Scope

The system can be taken further with real time ERP integration, cost based inventory optimisation, supplier performance analysis, dynamic lead time modelling and multi-warehouse inventory co-ordination.

### 12. Conclusion

Inventory IQ shows how technology, operations management and analytical decision making can be brought together in a single organisational system.

The fundamental objective is not to replace managerial judgement but to enhance it through meaningful, data driven insights.