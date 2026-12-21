# GreenMind — Smart Waste AI & Material Intelligence Platform (v3.0)

GreenMind is an AI-powered waste identification, component-level material intelligence, external material research, and circular telemetry platform powered by TensorFlow.js (`COCO-SSD` + `MobileNet v2`), optional Gemini Vision, Google OAuth 2.0, and a lightweight Python + SQLite backend (`server.py`).

## Live Deployments
- **Primary Preview (mayureshpolke36-sketch)**: https://mayureshpolke36-sketch.github.io/GreenMind/
- **Alternate Mirror (GreenMind-v3)**: https://mayureshpolke36-sketch.github.io/GreenMind-v3/
- **Original Deployment**: https://mayuresh-001.github.io/GreenMind/

---

## Key Features

- **Google OAuth 2.0 & Salted Auth**: Google Identity Services (GIS) OAuth sign-in alongside PBKDF2-HMAC-SHA256 backend authentication (`server.py`) and salted browser fallback for static hosting.
- **Dedicated User Portals & Data Isolation**: Strict user-isolated SQLite database (`greenmind.db`) and image retention (`uploads/`) when served by `server.py`, or workspace-isolated `localStorage` on GitHub Pages.
- **Multi-Model Vision & Quality Gate**: Server-side Gemini Vision (`/api/vision-classify` when `GEMINI_API_KEY` is set) with client-side `COCO-SSD` multi-object detection + `MobileNet v2` crop refinement and Laplacian-blur/lighting checks.
- **Material & Environmental Intelligence**: Component-level breakdown (primary material, secondary material, resin code), separated biodegradability/recyclability/compostability, and live Wikipedia REST / Google CSE material research (`/api/research`).
- **Telemetry Filtering, Exports & Analytics Studio**: Synchronized `REAL` vs `DEMO` filtering, full-schema CSV/JSON exports, interactive Chart.js analytics dashboard, and in-browser SQL Studio.

---

## Google Cloud Console OAuth 2.0 Setup

To enable your own production Google OAuth 2.0 Client ID for GreenMind:

### 1. Create / Select a Project in Google Cloud Console
1. Navigate to the [Google Cloud Console](https://console.cloud.google.com/).
2. Click the project dropdown at the top and select **New Project** (e.g., name it `GreenMind`).

### 2. Configure OAuth Consent Screen
1. In the sidebar, go to **APIs & Services > OAuth consent screen**.
2. Select User Type:
   - **External** (for any Google account user) or **Internal** (for Google Workspace organizations).
3. Fill in the App Information:
   - **App name**: `GreenMind`
   - **User support email**: Your email address
   - **Developer contact information**: Your email address
4. On the **Scopes** step, click **Add or Remove Scopes** and select:
   - `.../auth/userinfo.email`
   - `.../auth/userinfo.profile`
   - `openid`
5. On the **Test users** step (if in "Testing" publishing status), add the Google email addresses of anyone testing the application.

### 3. Create OAuth 2.0 Web Client ID
1. Navigate to **APIs & Services > Credentials**.
2. Click **+ CREATE CREDENTIALS** > **OAuth client ID**.
3. Select Application type: **Web application**.
4. Set Name: `GreenMind Web Client`.
5. Under **Authorized JavaScript origins**, click **+ ADD URI** and add:
   - `http://localhost:8080`
   - `http://127.0.0.1:8080`
   - `https://mayuresh-001.github.io`
   - `https://mayureshpolke36-sketch.github.io`
6. Click **CREATE**.
7. Copy your generated **Client ID** (formatted like `xxxxxxxxxxxx-xxxxxxxxxxxxxxxx.apps.googleusercontent.com`).
   > **Note on Security**: Client-side OAuth 2.0 uses only the public Client ID. **Never** include or expose a Client Secret in client-side frontend code.
   > **Troubleshooting Error 401 (`invalid_client / Client missing a project id`)**: Google throws this error if you enter an email address or project name instead of the numeric OAuth Client ID. A valid Client ID must start with your numeric Project Number and end with `.apps.googleusercontent.com`.

### 4. Connect Client ID to GreenMind
You can configure your Client ID in two ways:
- **Interactive UI**: On the GreenMind login screen, click **⚙️ OAuth Config** at the bottom right of the card, paste your Client ID, and click **Save & Initialize**.
- **Code Default**: In `index.html`, set `DEFAULT_CLIENT_ID` inside `GOOGLE_AUTH_CONFIG`:
  ```javascript
  const GOOGLE_AUTH_CONFIG = {
    DEFAULT_CLIENT_ID: 'YOUR_CLIENT_ID.apps.googleusercontent.com',
    ...
  };
  ```

---

## Local Development & Quick Start

### 1. Launch Local Server
Run the Python v3.0 server (includes SQLite database, `/api/vision-classify`, and `/api/research`):
```bash
python -u server.py 8080
```
Or double-click `start_greenmind.bat` on Windows. *(Copy `.env.example` to `.env` if adding optional `GEMINI_API_KEY` or `GOOGLE_CSE_*` keys.)*

### 2. Access the Application
Open your browser to:
```text
http://localhost:8080/index.html
```

### 3. Authentication & Testing
- Sign in with **Google** or create an account with a User ID and password.
- Run the backend integration test suite: `python -u test_platform_v3.py`.

---

## File Structure

```text
├── index.html             # Single-page frontend (TF.js COCO-SSD + MobileNet v2, GIS OAuth, SQL Studio, Analytics)
├── server.py              # Python v3.0 HTTP & SQLite server (/api/auth/*, /api/scans, /api/vision-classify, /api/research)
├── .env.example           # Template for optional GEMINI_API_KEY & GOOGLE_CSE_* env vars
├── test_platform_v3.py    # 19-case backend integration test suite
├── README.md              # Project documentation, live links, and OAuth setup instructions
├── start_greenmind.bat    # Windows local launcher
├── greenmind_eda.ipynb    # Jupyter notebook for offline telemetry and carbon impact analysis
└── screenshots/           # UI preview assets
```
