# Contributing to PolyVoice Studio (macOS)

1. Run `./setup.sh` on macOS (Apple Silicon M1–M4 or Intel).
2. Run checks before opening a PR:
   ```bash
   bash -n setup.sh build_mac_app.sh start_studio.command start_desktop.command start_voicebox.command
   PYTHONPATH=. repos/voicebox/backend/venv/bin/pytest -v studio/backend/tests/test_security_api.py
   cd studio/frontend && npx tsc --noEmit && npm run build
   ```
3. Never commit API keys, `.env`, `studio/data/*`, `repos/`, `.app`, or `.dmg` files.
