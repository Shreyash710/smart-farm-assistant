# Security

Smart Farm Assistant is designed for a single trusted user on a local computer.
The API has no user authentication. Anyone who can reach it may read field
history, change sensor readings or use configured provider credentials
indirectly through advisory requests. Keep the API and Vite proxy on loopback.
For shared access, put authentication, TLS, request limits and rate limits
in front of both services and restrict direct access to their ports.

## Running locally

- Keep provider keys on the backend. Browser bundles expose all VITE_ values.
- Use trusted model checkpoints and FAISS indexes only. Keep the cache private.
  The first run after the JSON cache change rebuilds the document cache.
- Review staged changes for local paths, private farm records and credentials.
  Ignore rules only affect untracked files. Revoke exposed keys immediately.
- Upload a still JPEG, PNG, BMP or WebP matching the filename extension.
  The limits are 10 MiB and 25 megapixels. Other POST bodies are limited to 256 KiB.
- Review dependency updates before merging. Run npm ci, npm audit, npm run
  typecheck and npm run build in frontend. Check Python dependencies with
  pip-audit in an isolated environment including the ML stack used locally.

## Reporting

Use the GitHub Security tab to report privately if available. Otherwise
open an issue requesting a private contact channel. Keep secrets, farm
records and reproduction details out of public issues.
