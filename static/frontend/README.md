# Atelier AI — Integrated Frontend

## Files
- `index.html` — Entry point (redirects to login or dashboard)
- `login.html` — Login page (POST /api/v1/auth/login)
- `register.html` — Registration page (POST /api/v1/auth/register)
- `dashboard.html` — Main overview with KPIs & dataset list
- `datasets.html` — Upload, browse, preview, delete datasets
- `analytics.html` — NL → SQL query engine with Plotly charts
- `chat.html` — Multi-turn AI chat with data context
- `insights.html` — Generate & browse AI business insights
- `api.js` — Shared API utilities (auth, fetch wrappers, helpers)

## Setup
1. Start your backend: `uvicorn app.main:app --reload`  
   Default URL: `http://localhost:8000`
2. Open `index.html` in a browser (or serve with any static file server)
3. On first load, you'll land on the login page. Click **"Change"** next to the API URL to set your backend URL if it differs from `http://localhost:8000`
4. Register an account, then log in

## API Base URL
The API base URL is stored in `localStorage` under `api_base`.  
Default: `http://localhost:8000`  
Change it from the login page footer.

## Pages & API Mapping

| Page | API Calls |
|------|-----------|
| Login | `POST /api/v1/auth/login` |
| Register | `POST /api/v1/auth/register` |
| Dashboard | `GET /datasets/`, `GET /analytics/dashboard/{id}`, `GET /analytics/history` |
| Datasets | `GET /datasets/`, `POST /datasets/upload`, `GET /datasets/{id}/preview`, `DELETE /datasets/{id}` |
| Analytics | `POST /analytics/query`, `GET /analytics/history`, `GET /datasets/` |
| Chat | `POST /analytics/chat`, `GET /datasets/` |
| Insights | `POST /insights/generate`, `GET /insights/`, `GET /insights/similar`, `POST /insights/{id}/upvote` |

## CORS
Ensure your backend allows `file://` origins or serve the frontend from a local server:
```
python -m http.server 3000
# then open http://localhost:3000
```

Add `http://localhost:3000` to `ALLOWED_ORIGINS` in your `.env`.
