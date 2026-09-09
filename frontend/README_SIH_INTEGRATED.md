# Smart Farm Assistant — Bolt + v0 Integrated Frontend

This frontend keeps the Bolt.new Vite/React structure and field-scan UI, while incorporating the useful v0 architecture/components and aligning everything to the real Smart Farm FastAPI response schema.

## What is wired
- Dashboard
- Field Scan
- AgroGPT
- Field History (session/local-storage history)
- Sensors
- English / Hindi live toggle
- FastAPI direct integration (`/health`, `/crops`, `/scan`, `/advisory`)
- Existing backend stays unchanged

## Run
```powershell
cd <this-folder>
npm install
$env:VITE_API_BASE_URL="http://127.0.0.1:8000"
npm run dev
```

Then open the Vite URL shown by the terminal (normally http://localhost:5173).

## Keep the existing backend
Run the existing FastAPI server separately on port 8000 using the commands already used for the SIH project.

Do not copy `.env`, model files, datasets, or `.venv` into this frontend project.
