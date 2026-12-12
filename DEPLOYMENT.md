# AI Estate deployment and configuration

## Local launch

From the repository root:

```powershell
Set-Location ".\RealEEsstateAI"
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Or use the repository `run.bat`.

## Administrator configuration

Set these server-side environment variables:

- `AI_ESTATE_ADMIN_USERNAME`
- `AI_ESTATE_ADMIN_PASSWORD`
- `AI_ESTATE_ADMIN_EMAIL`

The password must be at least 12 characters. Copy `.env.example` to `.env`
for local development and replace the placeholders. Do not commit `.env`.

For Streamlit Community Cloud, add the same names under **App settings >
Secrets**. The application supports both environment variables and
Streamlit secrets.

## Rollback

Before the redesign, this repository was tagged:

```powershell
git tag ai-estate-pre-redesign-20261212
```

To return to the pre-redesign source without changing the local data files:

```powershell
git switch main
git restore --source ai-estate-pre-redesign-20261212 -- .
```
