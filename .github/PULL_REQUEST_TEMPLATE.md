## Summary
<!-- Describe what this PR changes and why -->

## Verification Checklist (macOS)
- [ ] `npx tsc --noEmit && npm run build` passes in `studio/frontend`
- [ ] `pytest studio/backend/tests/test_security_api.py` passes
- [ ] `bash -n setup.sh build_mac_app.sh *.command` passes
- [ ] No API keys, `.env`, `studio/data/*`, `.app`, or `.dmg` files are committed
