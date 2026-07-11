import React, { useState, useEffect, useRef, useMemo } from 'react';
import { 
  Play, 
  Square, 
  Activity, 
  TrendingUp, 
  TrendingDown, 
  Terminal, 
  Settings, 
  AlertTriangle, 
  CheckCircle2, 
  RefreshCw, 
  Sliders, 
  Database, 
  Cpu, 
  History, 
  Filter,
  X,
  Search,
  Sparkles,
  ChevronDown
} from 'lucide-react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend
} from 'recharts';

import './App.css';

const SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'AVAXUSDT', 'DOGEUSDT'];
const SYMBOL_COLORS = {
  BTCUSDT: '#f59e0b',
  ETHUSDT: '#8b5cf6',
  SOLUSDT: '#10b981',
  BNBUSDT: '#f3ba2f',
  AVAXUSDT: '#e84142',
  DOGEUSDT: '#cca352'
};
const SPECIALIST_LABELS = {
  lgbm: 'LightGBM Specialist',
  xgboost: 'XGBoost Specialist',
  catboost: 'CatBoost Specialist',
  lstm: 'LSTM Deep Forecaster',
  transformer: 'Transformer Deep Forecaster',
  tft: 'Temporal Fusion Transformer',
  neuralode: 'NeuralODE Transformer',
  darwin: '🧬 Darwin Evolutionary Agent',
  meta_king: '👑 Meta-King consensus',
  all: '🧬 Complete Royal Council (All Models)'
};

function CandleCountdown({ nextCloseUtc, status, fetchState }) {
  const [timeState, setTimeState] = useState({
    secondsLeft: null,
    formatted: '00:00',
    progressPct: 0,
    currentUtc: '00:00:00'
  });

  const lastFetchRef = useRef(0);

  useEffect(() => {
    if (!nextCloseUtc) {
      return;
    }

    const updateTimer = () => {
      const now = new Date();
      const currentUtcStr = now.toISOString().substring(11, 19);

      const target = new Date(nextCloseUtc);
      const difference = target.getTime() - now.getTime();

      if (difference <= 0) {
        setTimeState({
          secondsLeft: 0,
          formatted: '00:00',
          progressPct: 100,
          currentUtc: currentUtcStr
        });

        // Trigger proactive state fetch every 10s if stuck at 00:00
        const nowMs = Date.now();
        if (fetchState && nowMs - lastFetchRef.current > 10000) {
          lastFetchRef.current = nowMs;
          fetchState();
        }
        return;
      }

      const totalSeconds = Math.floor(difference / 1000);
      const minutes = Math.floor(totalSeconds / 60);
      const displaySeconds = totalSeconds % 60;
      
      const formatted = `${minutes.toString().padStart(2, '0')}:${displaySeconds.toString().padStart(2, '0')}`;
      
      const candleSeconds = 15 * 60; 
      const elapsedSeconds = Math.max(0, candleSeconds - totalSeconds);
      const progressPct = Math.min(100, (elapsedSeconds / candleSeconds) * 100);

      setTimeState({
        secondsLeft: totalSeconds,
        formatted,
        progressPct,
        currentUtc: currentUtcStr
      });
    };

    updateTimer();
    const intervalId = setInterval(updateTimer, 1000);
    return () => clearInterval(intervalId);
  }, [nextCloseUtc, fetchState]);

  if (!nextCloseUtc) {
    return (
      <div className="countdown-sync-box">
        <span className="text-muted text-xs animate-pulse">Initializing candle synchronization...</span>
      </div>
    );
  }

  let targetTimeStr = '';
  try {
    targetTimeStr = new Date(nextCloseUtc).toISOString().substring(11, 19);
  } catch (e) {
    targetTimeStr = 'N/A';
  }

  return (
    <div className="premium-countdown-container">
      <div className="countdown-main-row">
        {status === 'INFERENCE' || timeState.secondsLeft === 0 ? (
          <span className="countdown-digits font-mono text-warning animate-pulse">⚙️⚙️:⚙️⚙️</span>
        ) : (
          <span className="countdown-digits font-mono">{timeState.formatted}</span>
        )}
        <div className="countdown-details-col">
          <span className="countdown-status-text font-mono text-cyan">
            {status === 'INFERENCE' || timeState.secondsLeft === 0 
              ? 'Executing Meta-King Inference...' 
              : `Waiting ${timeState.secondsLeft}s for 15m candle close`}
          </span>
          <span className="countdown-utc-time text-muted font-mono">
            Current: {timeState.currentUtc} UTC | Target: {targetTimeStr} UTC
          </span>
        </div>
      </div>
      <div className="candle-progress-track" title={`Candle Progress: ${timeState.progressPct.toFixed(0)}%`}>
        <div className={`candle-progress-fill ${status === 'INFERENCE' || timeState.secondsLeft === 0 ? 'bg-warning animate-pulse' : ''}`} style={{ width: `${timeState.progressPct}%` }}></div>
      </div>
    </div>
  );
}

function ConsensusTelemetry({ telemetry, status, isLive, fetchState }) {
  if (!isLive) {
    return (
      <div className="telemetry-panel-stopped">
        <span className="text-muted font-mono text-xs">Runner Stopped</span>
      </div>
    );
  }

  if (!telemetry) {
    return (
      <div className="telemetry-panel-loading">
        <div className="telemetry-loading-text animate-pulse">
          ⏳ Synchronizing Consensus Engine...
        </div>
      </div>
    );
  }

  const { status: runStatus, next_candle_close_utc, last_inference } = telemetry;

  return (
    <div className="telemetry-widget">
      <div className="telemetry-countdown-section">
        <CandleCountdown nextCloseUtc={next_candle_close_utc} status={runStatus} fetchState={fetchState} />
      </div>

      {last_inference ? (
        <div className="inference-details">
          <div className="consensus-distribution-section">
            <span className="row-label text-xs text-muted">Consensus Probabilities:</span>
            <div className="probability-bar-container">
              <div 
                className="prob-segment up" 
                style={{ width: `${(last_inference.prob_up * 100).toFixed(1)}%` }}
                title={`Up: ${(last_inference.prob_up * 100).toFixed(1)}%`}
              ></div>
              <div 
                className="prob-segment neutral" 
                style={{ width: `${(last_inference.prob_neutral * 100).toFixed(1)}%` }}
                title={`Neutral: ${(last_inference.prob_neutral * 100).toFixed(1)}%`}
              ></div>
              <div 
                className="prob-segment down" 
                style={{ width: `${(last_inference.prob_down * 100).toFixed(1)}%` }}
                title={`Down: ${(last_inference.prob_down * 100).toFixed(1)}%`}
              ></div>
            </div>
            <div className="prob-labels-row font-mono text-xs">
              <span className="text-success">▲ {(last_inference.prob_up * 100).toFixed(0)}%</span>
              <span className="text-muted">◆ {(last_inference.prob_neutral * 100).toFixed(0)}%</span>
              <span className="text-danger">▼ {(last_inference.prob_down * 100).toFixed(0)}%</span>
            </div>
          </div>

          <div className="inference-metrics-row">
            <div className="metric-col">
              <span className="metric-label-xs text-muted">Last Signal</span>
              <strong className={`font-mono text-sm ${last_inference.direction === 1 ? 'text-success' : 'text-danger'}`}>
                {last_inference.direction === 1 ? 'LONG 📈' : 'SHORT 📉'} ({(last_inference.confidence * 100).toFixed(1)}%)
              </strong>
            </div>
            <div className="metric-col">
              <span className="metric-label-xs text-muted">Engine Latency</span>
              <strong className="font-mono text-sm text-cyan" title={`Features: ${last_inference.features_ms.toFixed(0)}ms | Specialists: ${last_inference.specialists_ms.toFixed(0)}ms | King: ${last_inference.king_ms.toFixed(0)}ms`}>
                ⏱ {last_inference.total_ms.toFixed(0)}ms
              </strong>
            </div>
          </div>
          
          {last_inference.rejection_reason && (
            <div style={{
              marginTop: '12px',
              padding: '8px 12px',
              backgroundColor: 'rgba(255, 60, 100, 0.1)',
              border: '1px solid rgba(255, 60, 100, 0.3)',
              borderRadius: '6px'
            }}>
              <span className="text-danger text-xs" style={{ fontWeight: '600' }}>⚠️ SIGNAL REJECTED:</span>
              <div className="text-muted text-xs font-mono" style={{ marginTop: '4px' }}>
                {last_inference.rejection_reason}
              </div>
            </div>
          )}
        </div>
      ) : (
        <div className="no-inference-data text-muted text-xs">
          Awaiting first closed candle inference...
        </div>
      )}
    </div>
  );
}

export default function App() {
  // Connection states
  const [wsConnected, setWsConnected] = useState(false);
  const [wsError, setWsError] = useState(false);

  // Real-time running UTC Clock
  const [currentUtcTime, setCurrentUtcTime] = useState('');

  useEffect(() => {
    const updateTime = () => {
      const now = new Date();
      setCurrentUtcTime(now.toISOString().substring(11, 19));
    };
    updateTime();
    const interval = setInterval(updateTime, 1000);
    return () => clearInterval(interval);
  }, []);
  
  // App state
  const [state, setState] = useState({
    timestamp: null,
    positions: SYMBOLS.reduce((acc, s) => ({ ...acc, [s]: null }), {}),
    kpis: SYMBOLS.reduce((acc, s) => ({ ...acc, [s]: null }), {}),
    telemetry: SYMBOLS.reduce((acc, s) => ({ ...acc, [s]: null }), {})
  });
  const [runnerStatuses, setRunnerStatuses] = useState(
    SYMBOLS.reduce((acc, s) => ({ ...acc, [s]: 'STOPPED' }), {})
  );
  const [circuitBreakers, setCircuitBreakers] = useState(
    SYMBOLS.reduce((acc, s) => ({ ...acc, [s]: { active_drawdown: 0.0, recent_loss_streak: 0 } }), {})
  );
  const [trainingStatus, setTrainingStatus] = useState({
    running: false,
    script: '',
    progress_pct: 0,
    elapsed_s: 0
  });

  const [backtestStatus, setBacktestStatus] = useState({
    running: false,
    model: '',
    symbol: '',
    progress_pct: 0,
    elapsed_s: 0
  });

  // Logs state
  const [activeLogTab, setActiveLogTab] = useState('BTCUSDT');
  const [logBuffers, setLogBuffers] = useState({
    ...SYMBOLS.reduce((acc, s) => ({ ...acc, [s]: [] }), {}),
    Training: [],
    Backtest: []
  });
  const [logFilter, setLogFilter] = useState('');
  const logPreRefs = {
    BTCUSDT: useRef(null),
    ETHUSDT: useRef(null),
    SOLUSDT: useRef(null),
    BNBUSDT: useRef(null),
    AVAXUSDT: useRef(null),
    DOGEUSDT: useRef(null),
    Training: useRef(null),
    Backtest: useRef(null)
  };
  const logIndicesRef = useRef({
    ...SYMBOLS.reduce((acc, s) => ({ ...acc, [s]: 0 }), {}),
    Training: 0,
    Backtest: 0
  });

  // Backtest form states
  const [backtestModel, setBacktestModel] = useState('king_meta');
  const [backtestSymbol, setBacktestSymbol] = useState('BTCUSDT');
  const [backtestTp, setBacktestTp] = useState(0.015);
  const [backtestSl, setBacktestSl] = useState(0.005);
  const [backtestConfMin, setBacktestConfMin] = useState(0.60);
  const [backtestUseDynamic, setBacktestUseDynamic] = useState(false);
  const [backtestTpMult, setBacktestTpMult] = useState(1.5);
  const [backtestSlMult, setBacktestSlMult] = useState(2.0);
  const [backtestResultMetrics, setBacktestResultMetrics] = useState(null);
  const [backtestError, setBacktestError] = useState(null);

  // Equity & Trade History
  const [trades, setTrades] = useState(
    SYMBOLS.reduce((acc, s) => ({ ...acc, [s]: [] }), {})
  );
  const [chartActiveLines, setChartActiveLines] = useState(
    SYMBOLS.reduce((acc, s) => ({ ...acc, [s]: true }), {})
  );
  
  // Table Filters
  const [tableFilterSymbol, setTableFilterSymbol] = useState('ALL');
  const [tableFilterDirection, setTableFilterDirection] = useState('ALL');
  const [tableSortConfig, setTableSortConfig] = useState({ key: 'timestamp', direction: 'desc' });

  // Control Form States
  const [trainingTargetSymbol, setTrainingTargetSymbol] = useState('BTCUSDT');
  const [trainingModelType, setTrainingModelType] = useState('lgbm');
  const [actionLoading, setActionLoading] = useState({});

  // WS instance ref
  const wsRef = useRef(null);

  // Track previous trade counts to detect new closed trades from KPI diffs
  const prevTradeCountsRef = useRef(
    SYMBOLS.reduce((acc, s) => ({ ...acc, [s]: -1 }), {})
  );

  // Initial Load & Load Trades
  useEffect(() => {
    fetchState();
    SYMBOLS.forEach(fetchTrades);
    
    // Connect WS
    connectWS();

    return () => {
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  // Fallback HTTP polling if WebSocket is disconnected
  useEffect(() => {
    const pollInterval = setInterval(() => {
      if (!wsConnected) {
        fetchState();
      }
    }, 5000); // Poll every 5s when WS is disconnected

    return () => clearInterval(pollInterval);
  }, [wsConnected]);

  // Safety-net: refresh trades every 60 seconds regardless of WS events
  useEffect(() => {
    const tradeRefreshInterval = setInterval(() => {
      SYMBOLS.forEach(fetchTrades);
    }, 60000);
    return () => clearInterval(tradeRefreshInterval);
  }, []);

  // Fetch initial REST states
  const fetchState = async () => {
    try {
      const res = await fetch('/api/state');
      if (res.ok) {
        const data = await res.json();
        setState({
          timestamp: data.timestamp,
          positions: data.positions || {},
          kpis: data.kpis || {},
          telemetry: data.telemetry || {}
        });
      }
      
      const runnerRes = await fetch('/api/runner/status');
      if (runnerRes.ok) {
        const runnerData = await runnerRes.json();
        setRunnerStatuses(runnerData);
      }

      const trainingRes = await fetch('/api/train/status');
      if (trainingRes.ok) {
        const trainingData = await trainingRes.json();
        setTrainingStatus(trainingData);
      }

      const backtestRes = await fetch('/api/backtest/status');
      if (backtestRes.ok) {
        const backtestData = await backtestRes.json();
        setBacktestStatus(backtestData);
      }
    } catch (err) {
      console.error('Error fetching initial state:', err);
    }
  };

  const fetchTrades = async (symbol) => {
    try {
      const res = await fetch(`/api/trades/${symbol}`);
      if (res.ok) {
        const data = await res.json();
        setTrades(prev => ({
          ...prev,
          [symbol]: data.trades || []
        }));
      }
    } catch (err) {
      console.error(`Error fetching trades for ${symbol}:`, err);
    }
  };

  // Connect WebSocket
  const connectWS = () => {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws`;
    
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;
    let heartbeatInterval = null;

    ws.onopen = () => {
      setWsConnected(true);
      setWsError(false);

      // Start client-to-server heartbeat to keep connection alive
      heartbeatInterval = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'ping' }));
        }
      }, 15000); // 15 seconds
    };

    ws.onclose = () => {
      setWsConnected(false);
      if (heartbeatInterval) {
        clearInterval(heartbeatInterval);
      }
      // Exponential reconnect
      setTimeout(connectWS, 3000);
    };

    ws.onerror = (e) => {
      setWsError(true);
      ws.close();
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'state_update') {
          setState({
            timestamp: data.timestamp,
            positions: data.positions || {},
            kpis: data.kpis || {},
            telemetry: data.telemetry || {}
          });
          
          if (data.runner_status) {
            setRunnerStatuses(data.runner_status);
          }
          
          if (data.training) {
            setTrainingStatus(data.training);
          }

          if (data.backtest) {
            setBacktestStatus(data.backtest);
          }
          
          if (data.circuit_breakers) {
            setCircuitBreakers(data.circuit_breakers);
          }

          // Detect new closed trades by comparing total_trades in KPIs.
          // If count increased, re-fetch that symbol's trade history so the
          // equity curve and history table reflect the new closed position.
          if (data.kpis) {
            SYMBOLS.forEach(sym => {
              const newCount = data.kpis[sym]?.total_trades ?? -1;
              const prevCount = prevTradeCountsRef.current[sym];
              if (prevCount !== -1 && newCount > prevCount) {
                fetchTrades(sym);
              }
              prevTradeCountsRef.current[sym] = newCount;
            });
          }
        } 
        else if (data.type === 'log_lines') {
          const { channel, lines } = data;
          if (lines && lines.length > 0) {
            setLogBuffers(prev => {
              const updated = [...prev[channel], ...lines];
              // Cap size
              if (updated.length > 500) updated.splice(0, updated.length - 500);
              return { ...prev, [channel]: updated };
            });
            
            // Auto scroll active tab
            setTimeout(() => {
              const pre = logPreRefs[channel].current;
              if (pre) {
                pre.scrollTop = pre.scrollHeight;
              }
            }, 50);
          }
        }
        else if (data.type === 'trade_closed') {
          // Refresh trades and KPIs
          fetchState();
          SYMBOLS.forEach(fetchTrades);
        }
      } catch (err) {
        console.error('Error handling WebSocket message:', err);
      }
    };
  };

  // Action Triggers
  const startRunner = async (symbol) => {
    setActionLoading(prev => ({ ...prev, [`runner-${symbol}`]: true }));
    try {
      const res = await fetch(`/api/runner/start/${symbol}`, { method: 'POST' });
      const data = await res.json();
      if (!data.success) {
        alert(data.message || 'Failed to start runner');
      } else {
        setRunnerStatuses(prev => ({ ...prev, [symbol]: 'LIVE' }));
      }
    } catch (e) {
      console.error(e);
    } finally {
      setActionLoading(prev => ({ ...prev, [`runner-${symbol}`]: false }));
    }
  };

  const stopRunner = async (symbol) => {
    setActionLoading(prev => ({ ...prev, [`runner-${symbol}`]: true }));
    try {
      const res = await fetch(`/api/runner/stop/${symbol}`, { method: 'POST' });
      const data = await res.json();
      if (!data.success) {
        alert(data.message || 'Failed to stop runner');
      } else {
        setRunnerStatuses(prev => ({ ...prev, [symbol]: 'STOPPED' }));
      }
    } catch (e) {
      console.error(e);
    } finally {
      setActionLoading(prev => ({ ...prev, [`runner-${symbol}`]: false }));
    }
  };

  const startAllRunners = async () => {
    setActionLoading(prev => ({ ...prev, 'runner-all': true }));
    try {
      await Promise.all(SYMBOLS.map(async sym => {
        if (runnerStatuses[sym] !== 'LIVE') {
          setActionLoading(prev => ({ ...prev, [`runner-${sym}`]: true }));
          try {
            const res = await fetch(`/api/runner/start/${sym}`, { method: 'POST' });
            const data = await res.json();
            if (data.success) {
              setRunnerStatuses(prev => ({ ...prev, [sym]: 'LIVE' }));
            }
          } finally {
            setActionLoading(prev => ({ ...prev, [`runner-${sym}`]: false }));
          }
        }
      }));
    } catch (e) {
      console.error(e);
    } finally {
      setActionLoading(prev => ({ ...prev, 'runner-all': false }));
    }
  };

  const stopAllRunners = async () => {
    setActionLoading(prev => ({ ...prev, 'runner-all': true }));
    try {
      await Promise.all(SYMBOLS.map(async sym => {
        if (runnerStatuses[sym] === 'LIVE') {
          setActionLoading(prev => ({ ...prev, [`runner-${sym}`]: true }));
          try {
            const res = await fetch(`/api/runner/stop/${sym}`, { method: 'POST' });
            const data = await res.json();
            if (data.success) {
              setRunnerStatuses(prev => ({ ...prev, [sym]: 'STOPPED' }));
            }
          } finally {
            setActionLoading(prev => ({ ...prev, [`runner-${sym}`]: false }));
          }
        }
      }));
    } catch (e) {
      console.error(e);
    } finally {
      setActionLoading(prev => ({ ...prev, 'runner-all': false }));
    }
  };

  const startTraining = async () => {
    setActionLoading(prev => ({ ...prev, 'train': true }));
    try {
      let endpoint = `/api/train/specialist/${trainingModelType}`;
      if (trainingModelType === 'all') {
        endpoint = '/api/train/all';
      } else if (trainingModelType === 'meta_king') {
        endpoint = '/api/train/meta-king';
      }
      
      const queryParam = trainingTargetSymbol ? `?symbol=${trainingTargetSymbol}` : '';
      const res = await fetch(`${endpoint}${queryParam}`, { method: 'POST' });
      const data = await res.json();
      if (!data.success) {
        alert(data.message || 'Failed to start training');
      } else {
        setTrainingStatus(prev => ({
          ...prev,
          running: true,
          script: trainingModelType === 'all' ? 'train_all_models.py' : 
                  trainingModelType === 'meta_king' ? 'train_meta_model.py' : `train_${trainingModelType}.py`,
          progress_pct: 0,
          elapsed_s: 0
        }));
        setActiveLogTab('Training');
      }
    } catch (e) {
      console.error(e);
    } finally {
      setActionLoading(prev => ({ ...prev, 'train': false }));
    }
  };

  const stopTraining = async () => {
    setActionLoading(prev => ({ ...prev, 'abort-train': true }));
    try {
      const res = await fetch('/api/train/stop', { method: 'POST' });
      const data = await res.json();
      if (!data.success) {
        alert(data.message || 'Failed to abort training');
      } else {
        setTrainingStatus({
          running: false,
          script: '',
          progress_pct: 0,
          elapsed_s: 0
        });
      }
    } catch (e) {
      console.error(e);
    } finally {
      setActionLoading(prev => ({ ...prev, 'abort-train': false }));
    }
  };

  const clearLogBuffer = () => {
    setLogBuffers(prev => ({
      ...prev,
      [activeLogTab]: []
    }));
  };

  const backtestPollRef = useRef(null);
  const backtestActiveModelRef = useRef(backtestModel);
  const backtestActiveSymbolRef = useRef(backtestSymbol);

  const fetchBacktestResults = async (model, symbol) => {
    const m = model || backtestActiveModelRef.current;
    const s = symbol || backtestActiveSymbolRef.current;
    try {
      const params = new URLSearchParams({ model: m, symbol: s, interval: '15m' });
      const res = await fetch(`/api/backtest/results?${params.toString()}`);
      if (res.ok) {
        const data = await res.json();
        setBacktestResultMetrics(data);
      } else {
        const err = await res.json();
        setBacktestError(err.error || 'Results not found');
      }
    } catch (e) {
      console.error(e);
      setBacktestError('Error retrieving results');
    }
  };

  // Poll /api/backtest/status every 1s until the job finishes, then load results
  const startBacktestPolling = (model, symbol) => {
    if (backtestPollRef.current) clearInterval(backtestPollRef.current);
    backtestPollRef.current = setInterval(async () => {
      try {
        const res = await fetch('/api/backtest/status');
        if (!res.ok) return;
        const data = await res.json();
        setBacktestStatus(data);
        if (!data.running) {
          clearInterval(backtestPollRef.current);
          backtestPollRef.current = null;
          await fetchBacktestResults(model, symbol);
        }
      } catch (e) {
        console.error('Status poll error:', e);
      }
    }, 1000);
  };

  const startBacktest = async () => {
    setActionLoading(prev => ({ ...prev, 'backtest': true }));
    setBacktestResultMetrics(null);
    setBacktestError(null);
    // Keep a snapshot of params in refs so polling closure can use them
    backtestActiveModelRef.current = backtestModel;
    backtestActiveSymbolRef.current = backtestSymbol;
    try {
      const params = new URLSearchParams({
        model: backtestModel,
        symbol: backtestSymbol,
        interval: '15m',
        tp: backtestTp,
        sl: backtestSl,
        conf_min: backtestConfMin,
        use_dynamic: backtestUseDynamic,
        tp_mult: backtestTpMult,
        sl_mult: backtestSlMult
      });
      const res = await fetch(`/api/backtest/run?${params.toString()}`, { method: 'POST' });
      const data = await res.json();
      if (!data.success) {
        setBacktestError(data.message || 'Failed to start backtest');
      } else {
        // Optimistic: mark as running immediately so UI reflects it
        setBacktestStatus(prev => ({ ...prev, running: true, model: backtestModel, symbol: backtestSymbol, elapsed_s: 0 }));
        setActiveLogTab('Backtest');
        // Start polling instead of relying on 2s WebSocket timing
        startBacktestPolling(backtestModel, backtestSymbol);
      }
    } catch (e) {
      console.error(e);
      setBacktestError(e.message || 'Error occurred starting backtest');
    } finally {
      setActionLoading(prev => ({ ...prev, 'backtest': false }));
    }
  };

  const stopBacktest = async () => {
    // Clear poll if still running
    if (backtestPollRef.current) {
      clearInterval(backtestPollRef.current);
      backtestPollRef.current = null;
    }
    setActionLoading(prev => ({ ...prev, 'abort-backtest': true }));
    try {
      const res = await fetch('/api/backtest/stop', { method: 'POST' });
      const data = await res.json();
      if (!data.success) {
        alert(data.message || 'Failed to stop backtest');
      } else {
        setBacktestStatus(prev => ({ ...prev, running: false }));
      }
    } catch (e) {
      console.error(e);
    } finally {
      setActionLoading(prev => ({ ...prev, 'abort-backtest': false }));
    }
  };

  // Format Helper for Logs
  const formatLogLine = (line) => {
    let className = 'log-line';
    if (line.includes('✅') || line.includes('📈') || line.includes('Entry') || line.includes('completed')) {
      className += ' log-success';
    } else if (line.includes('❌') || line.includes('📉') || line.includes('Circuit') || line.includes('FAILED')) {
      className += ' log-danger';
    } else if (line.includes('⏳') || line.includes('Waiting')) {
      className += ' log-muted';
    } else if (line.includes('⏱') || line.includes('Inference') || line.includes('CMD')) {
      className += ' log-info';
    }
    return <div key={line + Math.random()} className={className}>{line}</div>;
  };

  // Compile Equity Curve
  const equityChartData = useMemo(() => {
    // Collect all unique timestamps
    const allUniqueTimestamps = new Set();
    const tradeLists = [];
    
    SYMBOLS.forEach(sym => {
      if (chartActiveLines[sym]) {
        trades[sym].forEach(t => {
          if (t.timestamp) {
            allUniqueTimestamps.add(t.timestamp);
          }
        });
      }
    });

    const sortedTimestamps = Array.from(allUniqueTimestamps).sort();
    
    // Build rolling curve
    let runningPnL = SYMBOLS.reduce((acc, s) => ({ ...acc, [s]: 0.0 }), {});
    const dataPoints = [];

    // Initial point
    if (sortedTimestamps.length > 0) {
      dataPoints.push({
        timestamp: 'Initial',
        ...SYMBOLS.reduce((acc, s) => ({ ...acc, [s]: 0 }), {}),
        Total: 0
      });
    }

    sortedTimestamps.forEach(ts => {
      SYMBOLS.forEach(sym => {
        const matchingTrade = trades[sym].find(t => t.timestamp === ts);
        if (matchingTrade) {
          runningPnL[sym] += (parseFloat(matchingTrade.pnl_pct) || 0.0) * 100; // as %
        }
      });

      const pt = { timestamp: new Date(ts).toLocaleDateString() };
      let total = 0;
      SYMBOLS.forEach(sym => {
        if (chartActiveLines[sym]) {
          pt[sym] = parseFloat(runningPnL[sym].toFixed(3));
          total += runningPnL[sym];
        }
      });
      pt['Total'] = parseFloat(total.toFixed(3));
      dataPoints.push(pt);
    });

    return dataPoints;
  }, [trades, chartActiveLines]);

  // Compile Flat Trade List for Table
  const flattenedTrades = useMemo(() => {
    const list = [];
    SYMBOLS.forEach(sym => {
      trades[sym].forEach(t => {
        list.push({ ...t, symbol: sym });
      });
    });
    return list;
  }, [trades]);

  // Filtered and Sorted Trades
  const filteredTrades = useMemo(() => {
    let result = [...flattenedTrades];

    if (tableFilterSymbol !== 'ALL') {
      result = result.filter(t => t.symbol === tableFilterSymbol);
    }
    if (tableFilterDirection !== 'ALL') {
      const dirNum = tableFilterDirection === 'LONG' ? 1 : -1;
      result = result.filter(t => parseInt(t.direction) === dirNum);
    }

    // Sort
    const { key, direction } = tableSortConfig;
    result.sort((a, b) => {
      let aVal = a[key];
      let bVal = b[key];

      if (['entry_price', 'exit_price', 'pnl_pct', 'confidence', 'hours_held'].includes(key)) {
        aVal = parseFloat(aVal) || 0;
        bVal = parseFloat(bVal) || 0;
      }

      if (aVal < bVal) return direction === 'asc' ? -1 : 1;
      if (aVal > bVal) return direction === 'asc' ? 1 : -1;
      return 0;
    });

    return result;
  }, [flattenedTrades, tableFilterSymbol, tableFilterDirection, tableSortConfig]);

  const requestSort = (key) => {
    let direction = 'asc';
    if (tableSortConfig.key === key && tableSortConfig.direction === 'asc') {
      direction = 'desc';
    }
    setTableSortConfig({ key, direction });
  };

  // Find if any circuit breaker is active
  const activeCBBannerSymbol = useMemo(() => {
    for (const sym of SYMBOLS) {
      if (runnerStatuses[sym] === 'CIRCUIT_BREAK') {
        return sym;
      }
    }
    return null;
  }, [runnerStatuses]);

  return (
    <div className="dashboard-container">
      {/* Circuit Breaker Alert Banner */}
      {activeCBBannerSymbol && (
        <div className="cb-banner">
          <div className="cb-banner-content">
            <AlertTriangle className="cb-banner-icon animate-pulse" />
            <span>⚠ CIRCUIT BREAKER ACTIVE — {activeCBBannerSymbol} trading automatically suspended (Weekly Drawdown / Loss Streak hit)</span>
          </div>
        </div>
      )}

      {/* Top Navbar */}
      <header className="dashboard-header">
        <div className="header-brand">
          <Sparkles className="brand-logo text-cyan animate-pulse" />
          <div className="brand-text">
            <h1>NEURONOVA</h1>
            <p>Institutional Algorithmic Console</p>
          </div>
        </div>
        
        <div className="header-meta">
          {(() => {
            const totalPortfolioValue = SYMBOLS.reduce((sum, sym) => {
              const tel = state.telemetry ? state.telemetry[sym] : null;
              const cap = tel && tel.equity && tel.equity.capital ? parseFloat(tel.equity.capital) : 10000.0;
              return sum + cap;
            }, 0.0);
            const initialPortfolioValue = SYMBOLS.length * 10000.0;
            const totalReturnPct = (totalPortfolioValue - initialPortfolioValue) / initialPortfolioValue;
            return (
              <div className="header-portfolio font-mono" style={{ marginRight: '16px', display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span className="text-muted text-xs">AUM:</span>
                <span className="text-cyan text-sm font-bold">${totalPortfolioValue.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</span>
                <span className={totalReturnPct >= 0 ? "text-success text-xs font-bold" : "text-danger text-xs font-bold"}>
                  ({totalReturnPct >= 0 ? '+' : ''}{(totalReturnPct * 100).toFixed(2)}%)
                </span>
              </div>
            );
          })()}
          <div className={`connection-status ${wsConnected ? 'connected' : 'disconnected'}`}>
            <span className="status-dot"></span>
            <span>{wsConnected ? 'WS LIVE' : 'WS RECONNECTING...'}</span>
          </div>
          <div className="header-time">
            <span className="text-muted">UTC:</span>
            <span className="font-mono">{currentUtcTime || 'N/A'}</span>
          </div>
        </div>
      </header>

      {/* Main Grid View */}
      <main className="dashboard-main">
        {/* Positions Cards Row */}
        <section className="positions-grid">
          {SYMBOLS.map(symbol => {
            const pos = state.positions[symbol];
            const status = runnerStatuses[symbol];
            const isLive = status === 'LIVE';
            const isCB = status === 'CIRCUIT_BREAK';
            
            let cardClass = "position-card";
            if (isLive && pos) {
              cardClass += pos.direction === 1 ? " border-success" : " border-danger";
            }
            
            const tel = state.telemetry ? state.telemetry[symbol] : null;
            
            return (
              <div key={symbol} className={cardClass}>
                <div className="card-header">
                  <div className="symbol-label">
                    <h2>{symbol}</h2>
                    <span className="interval-badge">15m</span>
                  </div>

                  {tel && tel.equity && (
                    <div className="equity-badge font-mono" style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', lineHeight: 1.1 }}>
                      <span className="text-cyan text-xs font-bold">${parseFloat(tel.equity.capital).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</span>
                      <span className={tel.equity.total_return_pct >= 0 ? "text-success" : "text-danger"} style={{ fontSize: '10px' }}>
                        {tel.equity.total_return_pct >= 0 ? '+' : ''}{(tel.equity.total_return_pct * 100).toFixed(2)}%
                      </span>
                    </div>
                  )}
                  
                  <span className={`status-badge ${status.toLowerCase()}`}>
                    {status === 'LIVE' && '● LIVE'}
                    {status === 'STOPPED' && '○ STOPPED'}
                    {status === 'CIRCUIT_BREAK' && '⚡ CB BREAK'}
                  </span>
                </div>

                <div className="card-regime-bar font-mono">
                  {isLive && tel && tel.last_inference ? (
                    <div className="regime-info-row text-xs text-muted">
                      <span>Regime: <strong className="text-cyan">{tel.last_inference.regime === 0 ? 'Bearish 🐻' : tel.last_inference.regime === 2 ? 'Bullish 🐮' : 'Neutral ⚡'}</strong></span>
                      <span className="regime-divider">|</span>
                      <span>Req. Conf: <strong className="text-cyan">{(tel.last_inference.threshold * 100).toFixed(0)}%</strong></span>
                    </div>
                  ) : isLive ? (
                    <span className="text-muted text-xs animate-pulse">Waiting for first inference...</span>
                  ) : (
                    <span className="text-muted text-xs">Offline</span>
                  )}
                </div>

                {pos ? (
                  <div className="card-body">
                    <div className="direction-row">
                      <span className={`direction-badge ${pos.direction === 1 ? 'long' : 'short'}`}>
                        {pos.direction === 1 ? 'LONG 📈' : 'SHORT 📉'}
                      </span>
                      <div className="confidence-pill">
                        <span className="text-muted">Conf:</span>
                        <span className="font-mono">{(pos.confidence * 100).toFixed(1)}%</span>
                      </div>
                    </div>

                    <div className="price-metrics">
                      <div className="metric-box">
                        <span className="box-label">Entry Price</span>
                        <span className="box-value font-mono">${parseFloat(pos.entry_price).toLocaleString()}</span>
                      </div>
                      <div className="metric-box">
                        <span className="box-label">Current Price</span>
                        <span className="box-value font-mono text-cyan">${parseFloat(pos.live_current_price || pos.entry_price).toLocaleString()}</span>
                      </div>
                    </div>

                    {/* Progress slider bar towards TP / SL */}
                    <div className="tpsl-bar-container">
                      <div className="tpsl-labels">
                        <span className="text-danger">SL (${parseFloat(pos.entry_price * (1 - Math.abs(pos.sl_set) * pos.direction)).toFixed(2)})</span>
                        <span className="text-success">TP (${parseFloat(pos.entry_price * (1 + Math.abs(pos.tp_set) * pos.direction)).toFixed(2)})</span>
                      </div>
                      
                      <div className="tpsl-track">
                        {/* Calculate progress offset */}
                        {(() => {
                           const entry = parseFloat(pos.entry_price);
                           const cur = parseFloat(pos.live_current_price || pos.entry_price);
                           const dir = pos.direction;
                           const tp = entry * (1 + Math.abs(pos.tp_set) * dir);
                           const sl = entry * (1 - Math.abs(pos.sl_set) * dir);
                           
                           // Percentage position from SL to TP
                           let range = tp - sl;
                           let pct = 50;
                           let entry_pct = 50;
                           if (range !== 0) {
                             pct = ((cur - sl) / range) * 100;
                             pct = Math.max(0, Math.min(100, pct));
                             entry_pct = ((entry - sl) / range) * 100;
                             entry_pct = Math.max(0, Math.min(100, entry_pct));
                           }
                           return (
                             <>
                               <div className="tpsl-fill" style={{ width: `${pct}%` }}></div>
                               <div className="tpsl-node-entry" style={{ left: `${entry_pct}%` }}></div>
                               <div className="tpsl-node-current" style={{ left: `${pct}%` }}></div>
                             </>
                           );
                        })()}
                      </div>
                    </div>

                    {/* PnL Output Display */}
                    <div className="pnl-section">
                      <div className="pnl-row" style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between' }}>
                        <span className="pnl-label">Unrealized PnL</span>
                        <div>
                          <span className={`pnl-value font-mono ${pos.unrealized_pnl_pct >= 0 ? 'text-success' : 'text-danger'}`}>
                            {pos.unrealized_pnl_pct >= 0 ? '+' : ''}{(pos.unrealized_pnl_pct * 100).toFixed(2)}%
                          </span>
                          {pos.unrealized_net_pnl_pct !== undefined && (
                            <span className={`font-mono text-xs ${pos.unrealized_net_pnl_pct >= 0 ? 'text-success' : 'text-danger'}`} style={{ marginLeft: '8px', opacity: 0.7 }}>
                              (Net: {pos.unrealized_net_pnl_pct >= 0 ? '+' : ''}{(pos.unrealized_net_pnl_pct * 100).toFixed(2)}%)
                            </span>
                          )}
                        </div>
                      </div>
                      <div className="pnl-sub-row">
                        <span className="text-muted">Est. USD Value</span>
                        <span className={`font-mono ${pos.unrealized_pnl_usd >= 0 ? 'text-success' : 'text-danger'}`}>
                          {pos.unrealized_pnl_usd >= 0 ? '+' : ''}${parseFloat(pos.unrealized_pnl_usd || 0).toFixed(2)}
                        </span>
                      </div>
                    </div>

                    <div className="details-grid">
                      <div className="detail-item">
                        <span>Size</span>
                        <strong className="font-mono">{parseFloat(pos.size).toFixed(3)}</strong>
                      </div>
                      <div className="detail-item">
                        <span>Duration</span>
                        <strong className="font-mono">{parseFloat(pos.hours_in_trade).toFixed(2)} hrs</strong>
                      </div>
                      <div className="detail-item">
                        <span>Regime</span>
                        <strong>{pos.regime === 0 ? '🐻 Bearish' : pos.regime === 2 ? '🐮 Bullish' : '⚡ Neutral'}</strong>
                      </div>
                      <div className="detail-item">
                        <span>Backtest Exp</span>
                        <strong className="font-mono text-cyan">{(parseFloat(pos.backtest_expected_pnl) * 100).toFixed(2)}%</strong>
                      </div>
                    </div>

                    <div className="active-pos-telemetry-border">
                      <ConsensusTelemetry telemetry={tel} status={status} isLive={isLive} fetchState={fetchState} />
                    </div>
                  </div>
                ) : (
                  <div className="card-body flat-position-body">
                    <div className="empty-position">
                      <span className="text-muted">No Active Position - System Flat</span>
                      {isCB && (
                        <div className="cb-badge text-danger">
                          <AlertTriangle size={14} />
                          <span>Drawdown limit reached</span>
                        </div>
                      )}
                    </div>
                    
                    <div className="flat-pos-telemetry-border">
                      <ConsensusTelemetry telemetry={tel} status={status} isLive={isLive} fetchState={fetchState} />
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </section>

        {/* Command and Retraining Control */}
        <section className="control-deck">
          <div className="deck-panel runner-controls">
            <div className="panel-title">
              <Sliders className="title-icon text-cyan" />
              <h2>Runner Subprocess Manager</h2>
            </div>

            {/* Bulk controls */}
            <div className="runner-bulk-actions">
              <button
                id="btn-start-all-runners"
                className="btn-start-all"
                onClick={startAllRunners}
                disabled={actionLoading['runner-all'] || SYMBOLS.every(s => runnerStatuses[s] === 'LIVE')}
              >
                {actionLoading['runner-all']
                  ? <RefreshCw className="animate-spin" size={14} />
                  : <Play size={14} />}
                <span>Start All</span>
              </button>
              <button
                id="btn-stop-all-runners"
                className="btn-stop-all"
                onClick={stopAllRunners}
                disabled={actionLoading['runner-all'] || SYMBOLS.every(s => runnerStatuses[s] !== 'LIVE')}
              >
                {actionLoading['runner-all']
                  ? <RefreshCw className="animate-spin" size={14} />
                  : <Square size={14} />}
                <span>Stop All</span>
              </button>
            </div>

            <div className="panel-body">
              {SYMBOLS.map(symbol => {
                const status = runnerStatuses[symbol];
                const isLive = status === 'LIVE';
                const loading = actionLoading[`runner-${symbol}`];
                
                return (
                  <div key={symbol} className="runner-row">
                    <div className="runner-info">
                      <span className="runner-symbol font-mono">{symbol}</span>
                      <span className={`runner-state-dot ${status.toLowerCase()}`}></span>
                    </div>
                    
                    <div className="runner-actions">
                      <button 
                        onClick={() => startRunner(symbol)} 
                        disabled={isLive || loading}
                        className="btn-start"
                      >
                        {loading ? <RefreshCw className="animate-spin" size={14} /> : <Play size={14} />}
                        <span>Start</span>
                      </button>
                      <button 
                        onClick={() => stopRunner(symbol)} 
                        disabled={!isLive || loading}
                        className="btn-stop"
                      >
                        {loading ? <RefreshCw className="animate-spin" size={14} /> : <Square size={14} />}
                        <span>Stop</span>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="deck-panel train-controls">
            <div className="panel-title">
              <Cpu className="title-icon text-cyan" />
              <h2>Model Retraining Center</h2>
            </div>
            
            <div className="panel-body">
              <div className="train-controls-left">
              {trainingStatus.running ? (
                <div className="training-active-panel">
                  <div className="training-loader">
                    <RefreshCw className="animate-spin text-cyan" size={24} />
                    <div className="training-text">
                      <h3>Training in Progress...</h3>
                      <p className="font-mono text-muted">{trainingStatus.script}</p>
                    </div>
                  </div>
                  
                  {/* Progress wheel / bar */}
                  <div className="training-progress-container">
                    <div className="progress-bar-track">
                      <div className="progress-bar-fill" style={{ width: `${trainingStatus.progress_pct}%` }}></div>
                    </div>
                    <div className="progress-metrics font-mono">
                      <span>Elapsed: {Math.floor(trainingStatus.elapsed_s / 60)}m {Math.floor(trainingStatus.elapsed_s % 60)}s</span>
                      <span className="text-cyan">{trainingStatus.progress_pct}%</span>
                    </div>
                  </div>

                  <button 
                    onClick={stopTraining} 
                    disabled={actionLoading['abort-train']}
                    className="btn-abort-training"
                  >
                    <Square size={14} />
                    <span>Abort Training</span>
                  </button>
                </div>
              ) : (
                <div className="training-setup">
                  <div className="setup-fields">
                    <div className="form-group">
                      <label>Target Symbol</label>
                      <div className="select-wrapper">
                        <select 
                          value={trainingTargetSymbol} 
                          onChange={(e) => setTrainingTargetSymbol(e.target.value)}
                        >
                          {SYMBOLS.map(sym => <option key={sym} value={sym}>{sym}</option>)}
                          <option value="ALL">ALL SYMBOLS</option>
                        </select>
                        <ChevronDown className="select-arrow" size={14} />
                      </div>
                    </div>

                    <div className="form-group">
                      <label>Model Pipeline</label>
                      <div className="select-wrapper">
                        <select 
                          value={trainingModelType} 
                          onChange={(e) => setTrainingModelType(e.target.value)}
                        >
                          {Object.entries(SPECIALIST_LABELS).map(([k, label]) => (
                            <option key={k} value={k}>{label}</option>
                          ))}
                        </select>
                        <ChevronDown className="select-arrow" size={14} />
                      </div>
                    </div>
                  </div>

                  <button 
                    onClick={startTraining} 
                    disabled={actionLoading['train']}
                    className="btn-trigger-training"
                  >
                    <RefreshCw className={actionLoading['train'] ? 'animate-spin' : ''} size={14} />
                    <span>Start Retraining</span>
                  </button>
                </div>
              )}
              </div>

              {trainingStatus.macro_progress && Object.keys(trainingStatus.macro_progress).length > 0 && (
                <div className="train-controls-right">
                  <h3 style={{ marginBottom: '12px', fontSize: '1.05em', color: 'var(--text)' }}>Orchestrator Status</h3>
                  {Object.entries(trainingStatus.macro_progress).map(([sym, models]) => (
                    <div key={sym} className="macro-symbol-block">
                      <div className="macro-symbol-header">{sym}</div>
                      {Object.entries(models).map(([model, status]) => (
                        <div key={model} className="macro-model-item">
                          <span>{model}</span>
                          <span className="status-icon">{status}</span>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </section>

        {/* Backtesting Lab Section */}
        <section className="backtest-panel deck-panel">
          <div className="panel-title">
            <Sliders className="title-icon text-cyan" />
            <h2>Institutional Backtesting Lab & Walk-Through Exit Simulator</h2>
          </div>
          
          <div className="backtest-container">
            {/* Control Form Column */}
            <div className="backtest-form">
              <div className="setup-fields">
                <div className="form-group">
                  <label>Model Selection</label>
                  <div className="select-wrapper">
                    <select value={backtestModel} onChange={(e) => setBacktestModel(e.target.value)}>
                      <option value="king_meta">👑 King Meta (Consensus Model)</option>
                      <option value="lgbm">LightGBM Specialist</option>
                      <option value="xgboost">XGBoost Specialist</option>
                      <option value="catboost">CatBoost Specialist</option>
                      <option value="lstm">LSTM SSL Forecaster</option>
                      <option value="transformer">Transformer SSL Forecaster</option>
                      <option value="tft">Temporal Fusion Transformer</option>
                      <option value="neuralode">NeuralODE Transformer</option>
                      <option value="darwin_0">🧬 Darwin Elite Agent 1</option>
                      <option value="darwin_1">🧬 Darwin Elite Agent 2</option>
                      <option value="darwin_2">🧬 Darwin Elite Agent 3</option>
                      <option value="darwin_3">🧬 Darwin Elite Agent 4</option>
                      <option value="darwin_4">🧬 Darwin Elite Agent 5</option>
                    </select>
                    <ChevronDown className="select-arrow" size={14} />
                  </div>
                </div>

                <div className="form-group">
                  <label>Asset Symbol</label>
                  <div className="select-wrapper">
                    <select value={backtestSymbol} onChange={(e) => setBacktestSymbol(e.target.value)}>
                      {SYMBOLS.map(sym => <option key={sym} value={sym}>{sym}</option>)}
                    </select>
                    <ChevronDown className="select-arrow" size={14} />
                  </div>
                </div>

                <div className="form-group">
                  <label>Exit Strategy</label>
                  <div className="select-wrapper">
                    <select value={backtestUseDynamic ? "true" : "false"} onChange={(e) => setBacktestUseDynamic(e.target.value === "true")}>
                      <option value="false">Fixed Profit Targets (TP/SL)</option>
                      <option value="true">Dynamic ATR-based (Walk-Through Exit)</option>
                    </select>
                    <ChevronDown className="select-arrow" size={14} />
                  </div>
                </div>

                <div className="form-group">
                  <label>Min Confidence (ConfMin)</label>
                  <input 
                    type="number" 
                    step="0.01" 
                    min="0.5" 
                    max="1.0" 
                    className="num-input"
                    value={backtestConfMin} 
                    onChange={(e) => setBacktestConfMin(parseFloat(e.target.value))} 
                  />
                </div>

                {!backtestUseDynamic ? (
                  <>
                    <div className="form-group">
                      <label>Take Profit (TP %)</label>
                      <input 
                        type="number" 
                        step="0.1" 
                        min="0.1" 
                        max="20.0" 
                        className="num-input"
                        value={backtestTp * 100} 
                        onChange={(e) => setBacktestTp(parseFloat(e.target.value) / 100)} 
                      />
                    </div>
                    <div className="form-group">
                      <label>Stop Loss (SL %)</label>
                      <input 
                        type="number" 
                        step="0.1" 
                        min="0.1" 
                        max="10.0" 
                        className="num-input"
                        value={backtestSl * 100} 
                        onChange={(e) => setBacktestSl(parseFloat(e.target.value) / 100)} 
                      />
                    </div>
                  </>
                ) : (
                  <>
                    <div className="form-group">
                      <label>ATR TP Multiplier (tp_mult)</label>
                      <input 
                        type="number" 
                        step="0.1" 
                        min="0.5" 
                        max="10.0" 
                        className="num-input"
                        value={backtestTpMult} 
                        onChange={(e) => setBacktestTpMult(parseFloat(e.target.value))} 
                      />
                    </div>
                    <div className="form-group">
                      <label>ATR SL Multiplier (sl_mult)</label>
                      <input 
                        type="number" 
                        step="0.1" 
                        min="0.5" 
                        max="10.0" 
                        className="num-input"
                        value={backtestSlMult} 
                        onChange={(e) => setBacktestSlMult(parseFloat(e.target.value))} 
                      />
                    </div>
                  </>
                )}
              </div>

              <div className="backtest-form-actions">
                {backtestStatus.running ? (
                  <div className="backtest-running-state">
                    <div className="run-details">
                      <RefreshCw className="animate-spin text-cyan" size={16} />
                      <span className="font-mono text-sm text-cyan">Simulating {backtestStatus.model}... {backtestStatus.elapsed_s}s</span>
                    </div>
                    <button onClick={stopBacktest} className="btn-stop-backtest">
                      <Square size={12} />
                      <span>Cancel Simulation</span>
                    </button>
                  </div>
                ) : (
                  <button onClick={startBacktest} disabled={actionLoading['backtest']} className="btn-run-backtest">
                    <Play size={12} />
                    <span>Run Simulation Suite</span>
                  </button>
                )}
              </div>
              
              {backtestError && (
                <div className="backtest-error">
                  <AlertTriangle size={14} />
                  <span>{backtestError}</span>
                </div>
              )}
            </div>

            {/* Results Column */}
            <div className="backtest-results-panel">
              {backtestResultMetrics ? (
                <div className="metrics-content">
                  <div className="metrics-grid">
                    <div className="metric-box">
                      <span className="metric-label">Final Balance</span>
                      <span className="metric-value text-cyan">${parseFloat(backtestResultMetrics.final_balance || 0).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Total Return</span>
                      <span className={`metric-value ${parseFloat(backtestResultMetrics.return_pct || 0) >= 0 ? 'text-success' : 'text-danger'}`}>
                        {parseFloat(backtestResultMetrics.return_pct || 0) >= 0 ? '+' : ''}{parseFloat(backtestResultMetrics.return_pct || 0).toFixed(2)}%
                      </span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Total Trades</span>
                      <span className="metric-value">{backtestResultMetrics.num_trades}</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Win Rate</span>
                      <span className="metric-value text-cyan">{parseFloat(backtestResultMetrics.winrate || 0).toFixed(1)}%</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Max Drawdown</span>
                      <span className="metric-value text-danger">{parseFloat(backtestResultMetrics.max_drawdown_pct || 0).toFixed(2)}%</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Sharpe Ratio</span>
                      <span className="metric-value">{parseFloat(backtestResultMetrics.sharpe || 0).toFixed(2)}</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Profit Factor</span>
                      <span className="metric-value">{parseFloat(backtestResultMetrics.profit_factor || 0).toFixed(2)}</span>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">Underwater Time</span>
                      <span className="metric-value text-muted">{parseFloat(backtestResultMetrics.underwater_pct || 0).toFixed(1)}%</span>
                    </div>
                  </div>

                  <div className="backtest-image-container">
                    <img 
                      src={`/api/reporting/backtest_${backtestModel}_${backtestSymbol}_15m.png?t=${Date.now()}`} 
                      alt="Equity and Trade Performance Chart" 
                      className="backtest-chart-img" 
                    />
                  </div>
                </div>
              ) : backtestStatus.running ? (
                <div className="backtest-placeholder">
                  <RefreshCw className="animate-spin text-cyan" size={32} />
                  <p className="text-muted mt-3">Simulation in progress. Logs are being streamed to the console below.</p>
                </div>
              ) : (
                <div className="backtest-placeholder">
                  <Activity size={32} className="text-muted" />
                  <p className="text-muted mt-3">Select parameters and click "Run Simulation Suite" to view equity curve and metrics.</p>
                </div>
              )}
            </div>
          </div>
        </section>

        {/* Global KPIs Panel */}
        <section className="kpis-grid">
          {SYMBOLS.map(symbol => {
            const kpi = state.kpis[symbol];
            if (!kpi) return null;
            
            return (
              <div key={symbol} className="kpi-symbol-card">
                <h3>{symbol} KPIs</h3>
                <div className="kpi-items">
                  <div className="kpi-item">
                    <span className="kpi-label">Win Rate</span>
                    <span className={`kpi-val font-mono text-${kpi.win_rate_color}`}>
                      {(kpi.win_rate * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="kpi-item">
                    <span className="kpi-label">Profit Factor</span>
                    <span className={`kpi-val font-mono text-${kpi.profit_factor_color}`}>
                      {kpi.profit_factor > 900 ? '∞' : kpi.profit_factor.toFixed(2)}
                    </span>
                  </div>
                  <div className="kpi-item">
                    <span className="kpi-label">Avg R:R</span>
                    <span className="kpi-val font-mono">1:{kpi.avg_rr.toFixed(2)}</span>
                  </div>
                  <div className="kpi-item">
                    <span className="kpi-label">Weekly PnL</span>
                    <span className={`kpi-val font-mono ${kpi.weekly_pnl >= 0 ? 'text-success' : 'text-danger'}`}>
                      {kpi.weekly_pnl >= 0 ? '+' : ''}{(kpi.weekly_pnl * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="kpi-item">
                    <span className="kpi-label">Total Trades</span>
                    <span className="kpi-val font-mono text-cyan">{kpi.total_trades}</span>
                  </div>
                </div>
              </div>
            );
          })}
        </section>

        {/* Chart Panel */}
        <section className="chart-panel">
          <div className="panel-title">
            <TrendingUp className="title-icon text-cyan" />
            <h2>Equity Curves (Cumulative Return %)</h2>
            
            <div className="chart-toggles">
              {SYMBOLS.map(sym => (
                <button 
                  key={sym} 
                  onClick={() => setChartActiveLines(prev => ({ ...prev, [sym]: !prev[sym] }))}
                  className={`toggle-btn ${chartActiveLines[sym] ? 'active' : ''}`}
                >
                  <span className={`toggle-dot ${sym.toLowerCase()}`}></span>
                  <span>{sym}</span>
                </button>
              ))}
            </div>
          </div>

          <div className="chart-body" style={{ width: '100%', height: 350 }}>
            {equityChartData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={equityChartData}>
                  <CartesianGrid stroke="rgba(255,255,255,0.05)" />
                  <XAxis 
                    dataKey="timestamp" 
                    stroke="#64748b" 
                    fontSize={11}
                  />
                  <YAxis 
                    stroke="#64748b" 
                    fontSize={11}
                    unit="%"
                  />
                  <Tooltip 
                    contentStyle={{ 
                      backgroundColor: '#101426', 
                      borderColor: 'rgba(255,255,255,0.1)',
                      borderRadius: 8,
                      color: '#f1f5f9'
                    }}
                  />
                  <Legend verticalAlign="top" height={36} />
                  {SYMBOLS.map(sym => (
                    chartActiveLines[sym] && (
                      <Line 
                        key={sym}
                        type="monotone" 
                        dataKey={sym}
                        stroke={SYMBOL_COLORS[sym] || '#ffffff'}
                        strokeWidth={2}
                        dot={false}
                      />
                    )
                  ))}
                  <Line 
                    type="monotone" 
                    dataKey="Total" 
                    stroke="#00f5d4" 
                    strokeWidth={2}
                    strokeDasharray="4 4"
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="chart-empty text-muted">
                No trades loaded to construct the equity curves
              </div>
            )}
          </div>
        </section>

        {/* History Table */}
        <section className="history-panel">
          <div className="panel-title">
            <History className="title-icon text-cyan" />
            <h2>Historical Trade Audits</h2>
            
            <div className="table-filters">
              <div className="filter-group">
                <Filter size={14} className="text-muted" />
                <select 
                  value={tableFilterSymbol} 
                  onChange={(e) => setTableFilterSymbol(e.target.value)}
                >
                  <option value="ALL">All Symbols</option>
                  {SYMBOLS.map(sym => <option key={sym} value={sym}>{sym}</option>)}
                </select>
              </div>
              <div className="filter-group">
                <select 
                  value={tableFilterDirection} 
                  onChange={(e) => setTableFilterDirection(e.target.value)}
                >
                  <option value="ALL">All Sides</option>
                  <option value="LONG">LONG</option>
                  <option value="SHORT">SHORT</option>
                </select>
              </div>
            </div>
          </div>

          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th onClick={() => requestSort('timestamp')}>Timestamp</th>
                  <th onClick={() => requestSort('symbol')}>Symbol</th>
                  <th onClick={() => requestSort('direction')}>Side</th>
                  <th onClick={() => requestSort('entry_price')}>Entry Price</th>
                  <th onClick={() => requestSort('exit_price')}>Exit Price</th>
                  <th onClick={() => requestSort('pnl_pct')}>PnL (%)</th>
                  <th onClick={() => requestSort('exit_reason')}>Exit Reason</th>
                  <th onClick={() => requestSort('hours_held')}>Hours Held</th>
                </tr>
              </thead>
              <tbody>
                {filteredTrades.length > 0 ? (
                  filteredTrades.map((t, idx) => {
                    const direction = parseInt(t.direction);
                    const pnlVal = parseFloat(t.pnl_pct);
                    return (
                      <tr key={t.timestamp + idx}>
                        <td className="font-mono">{new Date(t.timestamp).toLocaleString()}</td>
                        <td><strong>{t.symbol}</strong></td>
                        <td>
                          <span className={`side-badge ${direction === 1 ? 'long' : 'short'}`}>
                            {direction === 1 ? 'LONG' : 'SHORT'}
                          </span>
                        </td>
                        <td className="font-mono">${parseFloat(t.entry_price).toLocaleString()}</td>
                        <td className="font-mono">${parseFloat(t.exit_price).toLocaleString()}</td>
                        <td className={`font-mono ${pnlVal >= 0 ? 'text-success' : 'text-danger'}`}>
                          {pnlVal >= 0 ? '+' : ''}{(pnlVal * 100).toFixed(2)}%
                        </td>
                        <td>
                          <span className={`reason-pill ${t.exit_reason.toLowerCase().replace(' ', '_')}`}>
                            {t.exit_reason}
                          </span>
                        </td>
                        <td className="font-mono">{parseFloat(t.hours_held).toFixed(1)}h</td>
                      </tr>
                    );
                  })
                ) : (
                  <tr>
                    <td colSpan="8" className="empty-row text-muted">No trade history matching filters</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        {/* Live Terminal Logs */}
        <section className="terminal-panel">
          <div className="panel-header">
            <div className="terminal-tabs">
              <div className="panel-title">
                <Terminal className="title-icon text-cyan" />
                <h2>Live Log Consoles</h2>
              </div>
              
              <div className="tab-buttons">
                {SYMBOLS.map(sym => (
                  <button 
                    key={sym} 
                    onClick={() => setActiveLogTab(sym)}
                    className={`tab-btn ${activeLogTab === sym ? 'active' : ''}`}
                  >
                    {sym}
                  </button>
                ))}
                <button 
                  onClick={() => setActiveLogTab('Training')}
                  className={`tab-btn ${activeLogTab === 'Training' ? 'active' : ''}`}
                >
                  Training
                </button>
                <button 
                  onClick={() => setActiveLogTab('Backtest')}
                  className={`tab-btn ${activeLogTab === 'Backtest' ? 'active' : ''}`}
                >
                  Backtest Simulation
                </button>
              </div>
            </div>

            <div className="terminal-actions">
              <div className="search-box">
                <Search size={14} className="text-muted" />
                <input 
                  type="text" 
                  placeholder="Filter logs..." 
                  value={logFilter}
                  onChange={(e) => setLogFilter(e.target.value)}
                />
                {logFilter && <X size={14} className="clear-search" onClick={() => setLogFilter('')} />}
              </div>
              
              <button className="btn-clear-logs" onClick={clearLogBuffer}>
                Clear Console
              </button>
            </div>
          </div>

          <div className="terminal-body">
            <pre ref={logPreRefs[activeLogTab]}>
              {logBuffers[activeLogTab] && logBuffers[activeLogTab].length > 0 ? (
                logBuffers[activeLogTab]
                  .filter(line => line.toLowerCase().includes(logFilter.toLowerCase()))
                  .map(formatLogLine)
              ) : (
                <div className="empty-logs text-muted">No log lines streamed yet...</div>
              )}
            </pre>
          </div>
        </section>
      </main>

      <footer className="dashboard-footer">
        <p>© 2026 Neuronova Trading Syndicate. Authorized Operations Only.</p>
      </footer>
    </div>
  );
}
