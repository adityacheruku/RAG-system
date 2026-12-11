# Contributing

Thank you for helping improve this experimental local prototype. Check existing issues before starting substantial work. For a new idea, discuss scope in an issue first. Do not post credentials, sensitive URLs, scraped private content or security vulnerabilities in public issues.

1. Fork the repository and create a focused branch.
2. Use Python 3.11 on Windows for the currently documented environment; follow the README to install dependencies.
3. Add or update meaningful tests. Run `python -m unittest discover -s tests -v` and `python -m pip check`. Tests must mock external providers and must not require credentials or paid calls.
4. Open a pull request explaining the problem, change and verification. Identify limitations and changes in behavior.

The dependency lock was verified for the documented Windows/Python 3.11 environment. Do not use real credentials in test data. See SECURITY.md for private reporting. Project source is available under the MIT License; third-party components retain their own terms.
