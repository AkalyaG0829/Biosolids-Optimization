# 🌱 Kerala Biosolids Optimization with AI

This project was developed for the IIT Palakkad Hackathon.  
It provides an AI-driven solution for sustainable biosolids allocation in Kerala.  
The main deliverable is **solution.csv**, which contains optimized daily delivery plans based on rainfall, nitrogen demand, and carbon impact.

---

## 🚀 Key Features
- **ML Demand Forecasting**: Predicts nitrogen demand using rainfall and farm data.
- **Rain-Lock Enforcement**: Avoids deliveries during heavy rainfall to reduce leaching.
- **Carbon Accounting**: Tracks synthetic offset, SOC gain, transport emissions, and penalties.
- **Optimized Deliveries**: Generates `solution.csv` with farm-level allocations.

---

## 📂 Repository Structure
- `source_code/` → Core simulation and ML logic  
- `outputs/solution.csv` → **Main hackathon deliverable**  
- `outputs/summary_metrics.json` → Supporting sustainability metrics  
- `outputs/carbon_credits.png` → Visualization of daily carbon credits 
- `parameters.json` → Simulation configuration  
- `requirements.txt` → Python dependencies  

---

## 🛠️ Setup & Usage
Clone the repository and install dependencies:

## 📦 Requirements
- pandas  
- scikit-learn  
- matplotlib  
- numpy  


## Install with:
```bash
git clone https://github.com/<your-username>/biosolids-optimization.git
cd biosolids-optimization
pip install -r requirements.txt
python source_code/main.py
```

The optimized delivery plan will be saved as outputs/solution.csv.

## 📊 Outputs
- solution.csv → Optimized daily biosolids delivery plan (main submission file)
- summary_metrics.json → Aggregated sustainability metrics
- carbon_credits.png → Chart of daily net carbon credits (optional visualization)

## 💡 Impact Statement
This solution demonstrates how AI can optimize biosolids logistics for environmental sustainability.
By integrating rainfall data, carbon accounting, and ML-based demand forecasting, it enables smarter, climate-resilient decisions for agricultural waste reuse — reducing emissions, improving nutrient precision, and supporting farmers during monsoon conditions.

## 📜 License
MIT License — free to use, modify, and build upon.

## 🙏 Acknowledgments
Developed as part of the IIT Palakkad Hackathon 2026.


