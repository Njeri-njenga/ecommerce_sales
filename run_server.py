"""Helper to run the FastAPI app with uvicorn from the project root.
Usage:
  python run_server.py
This avoids import path issues when using `uvicorn` from inside the `app/` directory.
"""

import os

if __name__ == "__main__":
    # Ensure we're running from project root so `app` package imports resolve
    BASE = os.path.dirname(__file__)
    os.chdir(BASE)

    try:
        import uvicorn
    except Exception as e:
        print("Failed to import uvicorn:", e)
        raise

    # Use import string when reload=True so uvicorn can start the reloader correctly
    # This avoids the warning: "You must pass the application as an import string to enable 'reload' or 'workers'."
    # Disable auto-reload by default to avoid subprocess/reload-related crashes
    # (some native libs like MKL/Fortran runtimes can fault when the process is restarted by the reloader)
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
