# UniRoute Delivery Optimizer

**One Rider. Every Delivery. One Optimized Route.**

A Streamlit Python prototype solving a **priority-aware Traveling Salesman Problem (TSP)** across Dhaka using four optimization algorithms, built around two stakeholders (**Delivery Rider** and **Operations Manager**) and four unified screens (`Dashboard`, `Add parcel`, `Pickup`, `liveMapBd`).

---

## Quick Run (VS Code PowerShell)

**First-time setup & run (one line):**
```powershell
python -m venv .venv; Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt; streamlit run app.py
```

**Subsequent runs:**
```powershell
.\.venv\Scripts\Activate.ps1; streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Manager Invitation Code
```text
UNIROUTE-MANAGER-2026
```
Change `MANAGER_CODE` in `app.py` before sharing or deployment.

---

## Project Structure
```text
UniRoute_Delivery_Optimizer/
├── data/
│   └── dhaka_locations.csv    # 20 Dhaka landmarks (Badda, Gulshan, Banani, Dhanmondi, Mirpur)
├── algorithms.py              # Haversine matrix, 4 TSP algorithms, P0/P1/P2 priority wrapper
├── app.py                     # Streamlit UI, SQLite auth/DB, 4 screens, Folium map & charts
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```
