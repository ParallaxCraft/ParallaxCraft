# Security

ParallaxCraft is work in progress and only the latest snapshot gets fixes.

Please report a vulnerability privately through GitHub: **Security → Report a vulnerability** on
this repository (private vulnerability reporting). Do not open a public issue for it. We answer as
soon as we can and credit the report in the changelog unless you prefer otherwise.

Things in scope: reading a crafted photo, project or pipeline file that crashes the program in an
unsafe way or writes outside the project and export folders; the MCP server (`parallaxcraft-cli
mcp`) reaching files outside its roots.

The release binaries are not signed yet; check them against the `SHA256SUMS` of their release.
