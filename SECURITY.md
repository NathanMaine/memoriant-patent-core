# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | Yes      |

## API Key Handling

This library handles API keys (Anthropic, PatentsView, SerpAPI) with care:
- Keys are never logged (structlog filters sensitive fields)
- Keys are encrypted at rest when using the secrets module (AES-256-GCM)
- Keys are never included in error messages or stack traces
- The `key_hint` feature only stores the last 4 characters

## Reporting a Vulnerability

Please email nathan@memoriant.com with details. Do not open a public issue for security vulnerabilities.

We will acknowledge within 48 hours and provide a fix timeline within 7 days.
