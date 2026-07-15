# Phase 16: Telegram Bot for Remote Server and Inference Control - Plan

**Goal:** Build a Telegram bot interface to remotely monitor the trading server's status, live positions, and trigger start/stop commands for the inference/paper trading runner. Excludes training and testing controls. The bot should function as a standalone background process that interfaces with the server.

## Overview

This plan establishes the architecture and commands needed to create the Telegram bot process. We will introduce `python-telegram-bot` to the project and build `telegram_bot.py` with an interactive keyboard menu, robust access controls, and background polling for real-time notifications of trades and circuit breakers.

## Step 1: Add Dependencies
- **Task**: Modify `Neuronova/requirements.txt` to include `python-telegram-bot`.
- **Files**:
  - `[MODIFY]` `Neuronova/requirements.txt`
- **Action**: Add `python-telegram-bot>=20.8` to the list of requirements.
- **Validation**: Verify the dependency is added correctly.

## Step 2: Configuration and Security Setup
- **Task**: Create the configuration template and update gitignore.
- **Files**:
  - `[NEW]` `Neuronova/config/telegram_config.yaml.example`
  - `[MODIFY]` `.gitignore`
- **Action**: Create the template with `bot_token` and `allowed_user_id`. Ensure `.gitignore` ignores `telegram_config.yaml` to prevent leaking tokens.
- **Validation**: Check that `.gitignore` contains the config file.

## Step 3: Implement Telegram Bot Process
- **Task**: Create the standalone Telegram bot script.
- **Files**:
  - `[NEW]` `Neuronova/execution/telegram_bot.py`
- **Action**:
  - **Auth/Access Control**: Implement a handler or filter to ensure only the `allowed_user_id` from the config can execute commands.
  - **ProcessManager Integration**: Instantiate `ProcessManager` from `dashboard.process_manager` locally.
  - **Command Interface**: Add an `InlineKeyboardMarkup` returned by the `/start` command with options for Start/Stop (BTC, ETH, SOL), Status, and Positions. Add `CallbackQueryHandler` logic to parse interactions and route them to `ProcessManager`.
  - **Polling / Proactive Notifications**: Configure the bot's built-in `JobQueue` to run a polling task every 10 seconds. Check `active_position.json` for new or removed trades and `ProcessManager` for unexpected status changes or circuit breakers, sending alerts when detected.
- **Validation**: Run `python -m py_compile Neuronova/execution/telegram_bot.py` to ensure it contains no syntax errors.

## Verification

After executing this plan, manual verification will be required to:
1. Provide the actual `BOT_TOKEN` and `ALLOWED_USER_ID` in `telegram_config.yaml`.
2. Start the bot manually using `python Neuronova/execution/telegram_bot.py`.
3. Interact with the bot on Telegram using the `/start` command, clicking "Start BTC", checking the Status, and observing an authorized/unauthorized access attempt.
