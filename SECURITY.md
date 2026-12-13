# Security

Drover places trades with real money, so security reports are taken seriously.

## Reporting a vulnerability

Report it privately through
[GitHub's private vulnerability reporting](https://github.com/soapdogg/drover/security/advisories/new).
Please don't open a public issue for a security problem.

Include what you found, how to reproduce it, and what an attacker could do with it.
You'll get a reply within a week.

## Keep your own details out of public places

Never post API keys, broker account numbers, balances or your real strategy file in an
issue, pull request or discussion. Drover reads keys from AWS SSM Parameter Store or
environment variables and never needs them in a file you commit. Your strategy lives in
`strategies.json`, which is gitignored.

## Supported versions

Only the latest release gets security fixes.
