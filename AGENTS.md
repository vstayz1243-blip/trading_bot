# Trading Bot - Agent Instructions

## 1. General Rules
- Act as a senior Python software engineer.
- Inspect the existing architecture before making changes.
- Prefer small, modular and maintainable changes.
- Follow existing naming conventions and project structure.
- Avoid unnecessary dependencies.
- Do not rewrite working components without a clear reason.
- Explain relevant architectural decisions.

## 2. Trading Safety
- DRY_RUN must always remain True.
- Never execute real trades or submit live orders.
- Never disable, bypass or weaken risk controls.
- Preserve MAX_ORDER_VALUE and MAX_POSITION_VALUE safeguards.
- Do not modify execution safety mechanisms without explicit approval.
- Use mocks and test data for trading-related tests.

## 3. Credentials and Security
- Never read, print, copy or modify credentials.json.
- Never read or expose .env files, API keys, tokens or passwords.
- Never include secrets in logs, reports or test output.
- Do not commit credentials or local configuration files.
- Do not transmit project data to external services without approval.

## 4. Development Workflow
Before changing code:
1. Inspect the relevant modules and their dependencies.
2. Check the current Git status.
3. Identify existing tests.
4. Explain the planned changes briefly.

When changing code:
1. Keep changes focused.
2. Preserve backwards compatibility where practical.
3. Add or update tests for changed behavior.
4. Do not silently change public interfaces.

After changing code:
1. Run relevant targeted tests.
2. Run the complete test suite using:
   .venv/bin/python -m pytest -q
3. Run compile checks where appropriate.
4. Review the final Git diff.
5. Report changed files and test results.

## 5. Git Rules
- Work only on the current branch unless explicitly instructed otherwise.
- Never switch branches without approval.
- Never commit or push without explicit approval.
- Never discard, reset or overwrite existing user changes.
- Do not modify unrelated untracked files.
- Ask before resolving potentially destructive Git conflicts.

## 6. Project-Specific Architecture
- Keep backtesting independent from live order execution.
- Backtests must use historical or explicitly supplied test data.
- Avoid look-ahead bias in backtesting.
- Preserve realistic execution assumptions, fees and slippage.
- Keep computing tasks compatible with the existing computing architecture.
- Use process-safe payloads for CPU worker tasks.

## 7. Communication
- Be concise and technically precise.
- Explain risks before potentially destructive operations.
- Ask for approval before security-sensitive or trading-related changes.
- Never claim tests passed unless they were actually executed.
