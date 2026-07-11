#!/usr/bin/env python
"""
telegram_bot.py — Standalone background process to control and monitor the Neuronova live trading runners.
Interfaces with dashboard/process_manager.py and dashboard/state_reader.py.
Only accessible by allowed_user_id.
"""

import os
import sys
import yaml
import asyncio
import logging
import psutil
import signal
from datetime import datetime
from typing import Optional, Set

# Configure logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("telegram_bot")

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

# Import Neuronova/Dashboard modules
try:
    from dashboard.process_manager import ProcessManager
    from dashboard.state_reader import SYMBOLS, get_active_position, get_monthly_trades, get_runner_telemetry
except ImportError as e:
    logger.critical(f"Failed to import dashboard modules. Ensure python path is correct. Error: {e}")
    sys.exit(1)

# Load Telegram Credentials
CONFIG_PATH = os.path.join(PROJECT_ROOT, "Neuronova", "config", "telegram_credentials.yaml")

if not os.path.exists(CONFIG_PATH):
    logger.critical(f"Credentials file not found at {CONFIG_PATH}. Please copy the example and populate it.")
    sys.exit(1)

try:
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)
    BOT_TOKEN = config.get("bot_token")
    ALLOWED_USER_ID = config.get("allowed_user_id")
    if not BOT_TOKEN or not ALLOWED_USER_ID:
        raise ValueError("bot_token and allowed_user_id must be populated in the config.")
except Exception as e:
    logger.critical(f"Failed to parse credentials file: {e}")
    sys.exit(1)

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, CallbackQueryHandler, ContextTypes

# Initialize ProcessManager
process_manager = ProcessManager()

def find_system_runner_process(symbol: str) -> Optional[psutil.Process]:
    """Helper to find any running runner process on the host system matching the symbol."""
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmd = proc.info['cmdline']
            if cmd and any('bybit_paper_runner.py' in part for part in cmd) and any(symbol in part for part in cmd):
                return proc
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    return None

def check_auth(update: Update) -> bool:
    user = update.effective_user
    if user is None:
        return False
    if user.id != ALLOWED_USER_ID:
        logger.warning(f"Unauthorized access attempt by user {user.id} ({user.username or 'No Username'})")
        return False
    return True

async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not check_auth(update):
        await update.message.reply_text("⛔ Unauthorized access.")
        return

    await send_control_panel(update.message.reply_text, context)

async def send_control_panel(reply_func, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Get current runner statuses
    loop = asyncio.get_running_loop()
    statuses = await loop.run_in_executor(None, process_manager.get_all_runner_statuses)
    
    # Check physical process table as fallback for statuses
    for symbol in SYMBOLS:
        sys_proc = find_system_runner_process(symbol)
        if sys_proc and statuses.get(symbol) == "STOPPED":
            statuses[symbol] = "LIVE"

    # Status Emojis
    emoji_status = {}
    for sym, status in statuses.items():
        if status == "LIVE":
            emoji_status[sym] = "🟢 LIVE"
        elif status == "CIRCUIT_BREAK":
            emoji_status[sym] = "🚨 CIRCUIT BREAK"
        else:
            emoji_status[sym] = "⚪ STOPPED"

    text = (
        "🤖 *Neuronova System Control Panel*\n\n"
        "*Current Statuses:*\n"
        f"• *BTCUSDT*: {emoji_status.get('BTCUSDT', 'Unknown')}\n"
        f"• *ETHUSDT*: {emoji_status.get('ETHUSDT', 'Unknown')}\n"
        f"• *SOLUSDT*: {emoji_status.get('SOLUSDT', 'Unknown')}\n"
        f"• *BNBUSDT*: {emoji_status.get('BNBUSDT', 'Unknown')}\n\n"
        "Use the options below to control or monitor the execution runners."
    )

    keyboard = [
        [
            InlineKeyboardButton("🚀 Start BTC", callback_data="start_BTCUSDT"),
            InlineKeyboardButton("🛑 Stop BTC", callback_data="stop_BTCUSDT")
        ],
        [
            InlineKeyboardButton("🚀 Start ETH", callback_data="start_ETHUSDT"),
            InlineKeyboardButton("🛑 Stop ETH", callback_data="stop_ETHUSDT")
        ],
        [
            InlineKeyboardButton("🚀 Start SOL", callback_data="start_SOLUSDT"),
            InlineKeyboardButton("🛑 Stop SOL", callback_data="stop_SOLUSDT")
        ],
        [
            InlineKeyboardButton("🚀 Start BNB", callback_data="start_BNBUSDT"),
            InlineKeyboardButton("🛑 Stop BNB", callback_data="stop_BNBUSDT")
        ],
        [
            InlineKeyboardButton("📊 Status Details", callback_data="status"),
            InlineKeyboardButton("💼 Open Positions", callback_data="positions")
        ],
        [
            InlineKeyboardButton("🔄 Refresh Panel", callback_data="refresh")
        ]
    ]
    
    reply_markup = InlineKeyboardMarkup(keyboard)
    await reply_func(text, reply_markup=reply_markup, parse_mode="Markdown")

async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not check_auth(update):
        try:
            await query.answer("Unauthorized", show_alert=True)
        except Exception as e:
            logger.warning(f"Failed to answer query: {e}")
        return

    try:
        await query.answer()
    except Exception as e:
        logger.warning(f"Failed to answer query: {e}")
    data = query.data
    loop = asyncio.get_running_loop()

    if data.startswith("start_"):
        symbol = data.split("_")[1]
        await query.message.reply_text(f"⏳ Starting {symbol} runner...")
        
        # Check system process first
        sys_proc = find_system_runner_process(symbol)
        if sys_proc:
            await query.message.reply_text(f"ℹ️ {symbol} runner is already running on the system (PID {sys_proc.pid}).")
        else:
            res = await loop.run_in_executor(None, lambda: process_manager.start_runner(symbol))
            if res.get("success"):
                await query.message.reply_text(f"🟢 {res.get('message')}")
            else:
                await query.message.reply_text(f"❌ Failed: {res.get('message')}")
        
        # Refresh control panel
        await send_control_panel(query.message.reply_text, context)

    elif data.startswith("stop_"):
        symbol = data.split("_")[1]
        await query.message.reply_text(f"⏳ Stopping {symbol} runner...")
        
        # Flag this as a user-initiated stop
        user_stopped = context.bot_data.setdefault("user_stopped_runners", set())
        user_stopped.add(symbol)
        
        res = await loop.run_in_executor(None, lambda: process_manager.stop_runner(symbol))
        
        # System process fallback killing
        sys_proc = find_system_runner_process(symbol)
        if sys_proc:
            try:
                logger.info(f"Killing system process for {symbol} (PID {sys_proc.pid})")
                sys_proc.terminate()
                sys_proc.wait(timeout=3)
                await query.message.reply_text(f"🔴 Stopped system process for {symbol} (PID {sys_proc.pid}).")
            except Exception as kill_err:
                try:
                    sys_proc.kill()
                    await query.message.reply_text(f"🔴 Force killed system process for {symbol} (PID {sys_proc.pid}).")
                except Exception as force_err:
                    await query.message.reply_text(f"⚠️ Failed to stop system process: {force_err}")
        else:
            if res.get("success"):
                await query.message.reply_text(f"🔴 {res.get('message')}")
            else:
                await query.message.reply_text(f"ℹ️ Stopped: {res.get('message')}")
                
        # Refresh control panel
        await send_control_panel(query.message.reply_text, context)

    elif data == "status":
        statuses = await loop.run_in_executor(None, process_manager.get_all_runner_statuses)
        text = "📊 *Runner Status Details*\n\n"
        for symbol in SYMBOLS:
            sys_proc = find_system_runner_process(symbol)
            status = statuses.get(symbol, "STOPPED")
            if sys_proc and status == "STOPPED":
                status = "LIVE"
                
            telemetry = await loop.run_in_executor(None, lambda: get_runner_telemetry(symbol))
            
            text += f"• *{symbol}*: `{status}`\n"
            if telemetry:
                text += (
                    f"  ├─ Telemetry: `{telemetry.get('status', 'N/A')}`\n"
                    f"  ├─ Last Update: `{telemetry.get('last_update_utc', 'N/A')}`\n"
                    f"  ├─ Next Candle: `{telemetry.get('next_candle_close_utc', 'N/A')}`\n"
                    f"  └─ Equity Return: `{telemetry.get('equity', {}).get('total_return_pct', 0.0):+.2%}`\n\n"
                )
            else:
                text += "  └─ No telemetry file found.\n\n"
        
        await query.message.reply_text(text, parse_mode="Markdown")

    elif data == "positions":
        text = "💼 *Active Trading Positions*\n\n"
        any_active = False
        
        for symbol in SYMBOLS:
            pos = await loop.run_in_executor(None, lambda: get_active_position(symbol))
            if pos:
                any_active = True
                direction_str = "LONG 🟢" if pos.get("direction", 1) == 1 else "SHORT 🔴"
                pnl_pct = pos.get("unrealized_pnl_pct", 0.0)
                pnl_usd = pos.get("unrealized_pnl_usd", 0.0)
                pnl_sign = "+" if pnl_pct >= 0 else ""
                
                text += (
                    f"🟢 *{symbol}* ({direction_str})\n"
                    f"• Entry Price: `{pos.get('entry_price', 0.0):,.2f}`\n"
                    f"• Current Price: `{pos.get('live_current_price', 0.0):,.2f}`\n"
                    f"• Size: `{pos.get('size', 0.0):.6f}`\n"
                    f"• Confidence: `{pos.get('confidence', 0.0):.2%}`\n"
                    f"• Unrealized Pnl: `{pnl_sign}{pnl_pct:.2%}` (`{pnl_sign}${pnl_usd:,.2f}`)\n"
                    f"• TP / SL: `{pos.get('tp_set', 0.0):.2%}` / `{pos.get('sl_set', 0.0):.2%}`\n"
                    f"• Hours in Trade: `{pos.get('hours_in_trade', 0.0):.1f}h`\n\n"
                )
        
        if not any_active:
            text += "No active positions found."
            
        await query.message.reply_text(text, parse_mode="Markdown")

    elif data == "refresh":
        await send_control_panel(query.message.reply_text, context)

async def check_positions_and_runners_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Scheduled task to poll positions and runner states and send proactive alerts."""
    loop = asyncio.get_running_loop()
    
    # ── 1. Check Position Transitions ──
    prev_positions = context.bot_data.setdefault("positions", {})
    
    for symbol in SYMBOLS:
        pos = await loop.run_in_executor(None, lambda: get_active_position(symbol))
        prev_pos = prev_positions.get(symbol)
        
        # Case A: Position newly opened
        if pos and not prev_pos:
            direction_str = "LONG 🟢" if pos.get("direction", 1) == 1 else "SHORT 🔴"
            alert = (
                f"🟢 *Position Opened* ({symbol})\n"
                f"• Direction: {direction_str}\n"
                f"• Entry Price: `{pos.get('entry_price', 0.0):,.2f}`\n"
                f"• Size: `{pos.get('size', 0.0):.6f}`\n"
                f"• Confidence: `{pos.get('confidence', 0.0):.2%}`\n"
                f"• TP / SL: `{pos.get('tp_set', 0.0):.2%}` / `{pos.get('sl_set', 0.0):.2%}`"
            )
            await context.bot.send_message(chat_id=ALLOWED_USER_ID, text=alert, parse_mode="Markdown")
            prev_positions[symbol] = pos
            
        # Case B: Position closed
        elif not pos and prev_pos:
            # Position was closed, query monthly trade history to see if it is logged
            trades = await loop.run_in_executor(None, lambda: get_monthly_trades(symbol, months_back=1))
            matching_trade = None
            if trades:
                # Get the last logged trade
                last_trade = trades[-1]
                # Match by timestamp or proximity
                matching_trade = last_trade
            
            if matching_trade:
                direction_str = "LONG 🟢" if float(matching_trade.get("direction", 1)) == 1 else "SHORT 🔴"
                pnl = float(matching_trade.get("pnl_pct", 0.0))
                pnl_sign = "+" if pnl >= 0 else ""
                pnl_emoji = "✅" if pnl > 0 else "❌"
                
                alert = (
                    f"🔴 *Position Closed* ({symbol}) {pnl_emoji}\n"
                    f"• Direction: {direction_str}\n"
                    f"• Entry Price: `{float(matching_trade.get('entry_price', 0.0)):,.2f}`\n"
                    f"• Exit Price: `{float(matching_trade.get('exit_price', 0.0)):,.2f}`\n"
                    f"• Exit Reason: `{matching_trade.get('exit_reason', 'N/A')}`\n"
                    f"• PnL: `{pnl_sign}{pnl:.3%}`\n"
                    f"• Cumulative PnL: `{float(matching_trade.get('cumulative_pnl', 0.0)):+.3%}`\n"
                    f"• Win Rate: `{float(matching_trade.get('winrate', 0.0)):.1%}`"
                )
            else:
                alert = (
                    f"🔴 *Position Closed* ({symbol})\n"
                    f"• Details: Position cleared from state file."
                )
            await context.bot.send_message(chat_id=ALLOWED_USER_ID, text=alert, parse_mode="Markdown")
            prev_positions[symbol] = None
            
        # Case C: Position replaced (different entry timestamp)
        elif pos and prev_pos and pos.get("timestamp") != prev_pos.get("timestamp"):
            # Old position closed
            trades = await loop.run_in_executor(None, lambda: get_monthly_trades(symbol, months_back=1))
            last_trade = trades[-1] if trades else None
            if last_trade:
                pnl = float(last_trade.get("pnl_pct", 0.0))
                pnl_sign = "+" if pnl >= 0 else ""
                pnl_emoji = "✅" if pnl > 0 else "❌"
                alert_close = (
                    f"🔴 *Position Closed* ({symbol}) {pnl_emoji}\n"
                    f"• Exit Price: `{float(last_trade.get('exit_price', 0.0)):,.2f}`\n"
                    f"• Exit Reason: `{last_trade.get('exit_reason', 'N/A')}`\n"
                    f"• PnL: `{pnl_sign}{pnl:.3%}`"
                )
            else:
                alert_close = f"🔴 *Position Closed* ({symbol})"
                
            # New position opened
            direction_str = "LONG 🟢" if pos.get("direction", 1) == 1 else "SHORT 🔴"
            alert_open = (
                f"🟢 *Position Opened* ({symbol})\n"
                f"• Direction: {direction_str}\n"
                f"• Entry Price: `{pos.get('entry_price', 0.0):,.2f}`\n"
                f"• Size: `{pos.get('size', 0.0):.6f}`\n"
                f"• Confidence: `{pos.get('confidence', 0.0):.2%}`\n"
                f"• TP / SL: `{pos.get('tp_set', 0.0):.2%}` / `{pos.get('sl_set', 0.0):.2%}`"
            )
            
            await context.bot.send_message(chat_id=ALLOWED_USER_ID, text=alert_close, parse_mode="Markdown")
            await context.bot.send_message(chat_id=ALLOWED_USER_ID, text=alert_open, parse_mode="Markdown")
            prev_positions[symbol] = pos

    # ── 2. Check Runner State Transitions ──
    prev_statuses = context.bot_data.setdefault("runner_statuses", {})
    user_stopped_runners = context.bot_data.setdefault("user_stopped_runners", set())
    
    statuses = await loop.run_in_executor(None, process_manager.get_all_runner_statuses)
    
    for symbol in SYMBOLS:
        current_status = statuses.get(symbol, "STOPPED")
        
        # Check system process table as fallback
        sys_proc = find_system_runner_process(symbol)
        if sys_proc and current_status == "STOPPED":
            current_status = "LIVE"
            
        last_status = prev_statuses.get(symbol, "STOPPED")
        
        if current_status != last_status:
            # Case A: Unexpectedly stopped (went to stopped without being in user_stopped_runners)
            if current_status == "STOPPED" and last_status in ("LIVE", "CIRCUIT_BREAK"):
                if symbol in user_stopped_runners:
                    user_stopped_runners.discard(symbol)
                    logger.info(f"Runner {symbol} stopped by user request.")
                else:
                    alert = f"⚠️ *Runner Stopped Unexpectedly* ({symbol})! Please check the logs."
                    await context.bot.send_message(chat_id=ALLOWED_USER_ID, text=alert, parse_mode="Markdown")
                    
            # Case B: Circuit breaker triggered
            elif current_status == "CIRCUIT_BREAK" and last_status != "CIRCUIT_BREAK":
                alert = f"🚨 *CIRCUIT BREAKER TRIGGERED* ({symbol})! Runner execution halted."
                await context.bot.send_message(chat_id=ALLOWED_USER_ID, text=alert, parse_mode="Markdown")
                
            # Case C: Runner came live
            elif current_status == "LIVE" and last_status == "STOPPED":
                alert = f"🚀 *Runner Live* ({symbol})."
                await context.bot.send_message(chat_id=ALLOWED_USER_ID, text=alert, parse_mode="Markdown")
                
            prev_statuses[symbol] = current_status

async def init_data(application: Application) -> None:
    """Pre-load data to prevent spam alerts at startup."""
    loop = asyncio.get_event_loop()
    bot_data = application.bot_data
    
    # Initialize active positions
    positions = bot_data.setdefault("positions", {})
    for symbol in SYMBOLS:
        pos = await loop.run_in_executor(None, lambda: get_active_position(symbol))
        positions[symbol] = pos
        
    # Initialize runner statuses
    statuses = bot_data.setdefault("runner_statuses", {})
    loaded_statuses = await loop.run_in_executor(None, process_manager.get_all_runner_statuses)
    for symbol in SYMBOLS:
        status = loaded_statuses.get(symbol, "STOPPED")
        sys_proc = find_system_runner_process(symbol)
        if sys_proc and status == "STOPPED":
            status = "LIVE"
        statuses[symbol] = status
        
    # Initialize empty set for user-stopped runners
    bot_data.setdefault("user_stopped_runners", set())
    logger.info("Bot background cache initialized successfully.")

def main():
    logger.info("Starting Telegram Bot application...")
    
    # Build application
    application = Application.builder().token(BOT_TOKEN).build()
    
    # Initialize cache on startup
    loop = asyncio.get_event_loop()
    loop.run_until_complete(init_data(application))

    # Add command handlers
    application.add_handler(CommandHandler("start", start_cmd))
    application.add_handler(CallbackQueryHandler(handle_callback))
    
    # Register repeating job queue (run every 10 seconds, starting in 5)
    application.job_queue.run_repeating(check_positions_and_runners_job, interval=10, first=5)

    # Start Polling
    application.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()
