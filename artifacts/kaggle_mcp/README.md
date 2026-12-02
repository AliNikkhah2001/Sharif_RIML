# Kaggle MCP (Cursor)

Official remote MCP: `https://www.kaggle.com/mcp`  
Required OAuth scope: `resources.admin:*`

## Config
- Global/project `mcp.json` → `~/.cursor/mcp-wrappers/kaggle-mcp.sh`
- Token: `~/.kaggle/mcp_access_token` (OAuth with `resources.admin:*`)
- Fallback: `~/.kaggle/access_token`

## Verified
- `get_accelerator_quota` works (shows used + **reserved** GPU time)
- `get_notebook_session_status` / `get_notebook_info` / `search_notebooks` work
- `list_notebook_session_output` works (empty log while stuck)
- `cancel_notebook_session` still needs the real **kernel_session_id** (kernel id / versionNumber are denied)

## Refresh token
If MCP auth expires, re-run OAuth (Cursor Customize → MCP → kaggle → Login) or regenerate via
`https://www.kaggle.com/api/v1/oauth2/authorize` with PKCE and store the access token in
`~/.kaggle/mcp_access_token`.
