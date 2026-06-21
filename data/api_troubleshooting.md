# API Troubleshooting

If you receive 401 errors, verify the following:

1. Check API key and token scopes.
2. Confirm system clock (OAuth tokens are time-sensitive).
3. Inspect Authorization header: should be `Authorization: Bearer <token>`.
4. Check server logs for stack traces and request IDs.

Common error codes:
- 401: Unauthorized — invalid credentials
- 403: Forbidden — insufficient permissions
- 500: Internal server error — check server logs
