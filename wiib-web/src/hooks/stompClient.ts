export interface WsMessage {
  body: string;
}

type Callback = (msg: WsMessage) => void;

const RECONNECT_DELAY_MS = 5_000;
const HEARTBEAT_INTERVAL_MS = 15_000;

let ws: WebSocket | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
let heartbeatTimer: ReturnType<typeof setInterval> | null = null;
let connected = false;

// 同一 destination 可能有多个订阅者（引用计数：0->1 发 sub，1->0 发 unsub）
const subs = new Map<string, Set<Callback>>();

// 连接状态监听（壳层 LED 用）：注册即回推当前值，返回取消函数
const connListeners = new Set<(up: boolean) => void>();
function setConnected(up: boolean) {
  if (connected === up) return;
  connected = up;
  for (const cb of [...connListeners]) {
    try {
      cb(up);
    } catch {
      /* isolate listener errors */
    }
  }
}

export function onConnectionState(cb: (up: boolean) => void): () => void {
  connListeners.add(cb);
  cb(connected);
  return () => {
    connListeners.delete(cb);
  };
}

function buildWsUrl(): string {
  const wsProto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${wsProto}//${window.location.host}/ws/quotes`;
}

function clearTimers() {
  if (reconnectTimer !== null) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  if (heartbeatTimer !== null) {
    clearInterval(heartbeatTimer);
    heartbeatTimer = null;
  }
}

function sendFrame(payload: Record<string, string>) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function scheduleReconnect() {
  if (subs.size === 0 || reconnectTimer !== null) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    if (subs.size > 0) {
      connect();
    }
  }, RECONNECT_DELAY_MS);
}

function closeSocket() {
  clearTimers();
  const prev = ws;
  ws = null;
  if (prev) {
    prev.onopen = null;
    prev.onmessage = null;
    prev.onerror = null;
    prev.onclose = null;
    if (prev.readyState === WebSocket.OPEN || prev.readyState === WebSocket.CONNECTING) {
      prev.close();
    }
  }
  setConnected(false);
}

function connect() {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
    return;
  }
  clearTimers();

  let current: WebSocket;
  try {
    current = new WebSocket(buildWsUrl());
  } catch {
    ws = null;
    setConnected(false);
    scheduleReconnect();
    return;
  }
  ws = current;

  current.onopen = () => {
    if (ws !== current) return;
    setConnected(true);
    // 重连/首次建连后，为所有活跃订阅补发 sub
    for (const dest of subs.keys()) {
      sendFrame({ op: 'sub', dest });
    }
    heartbeatTimer = setInterval(() => {
      if (ws === current && current.readyState === WebSocket.OPEN) {
        sendFrame({ op: 'ping' });
      }
    }, HEARTBEAT_INTERVAL_MS);
  };

  current.onmessage = (event) => {
    if (ws !== current || typeof event.data !== 'string') return;
    let frame: { op?: unknown; dest?: unknown; body?: unknown };
    try {
      frame = JSON.parse(event.data) as { op?: unknown; dest?: unknown; body?: unknown };
    } catch {
      return;
    }
    if (frame.op === 'pong') return;
    if (typeof frame.dest !== 'string' || !('body' in frame)) return;

    const cbs = subs.get(frame.dest);
    if (!cbs || cbs.size === 0) return;

    const body = typeof frame.body === 'string' ? frame.body : JSON.stringify(frame.body);
    const msg: WsMessage = { body };
    for (const cb of [...cbs]) {
      try {
        cb(msg);
      } catch {
        /* isolate subscriber errors */
      }
    }
  };

  current.onerror = () => {
    if (ws !== current) return;
    if (current.readyState === WebSocket.OPEN || current.readyState === WebSocket.CONNECTING) {
      current.close();
    }
  };

  current.onclose = () => {
    if (ws !== current) return;
    clearTimers();
    ws = null;
    setConnected(false);
    scheduleReconnect();
  };
}

/** 强制重连 WS（保留现有订阅） */
export function reconnectWithIdentity() {
  const hadConnection = ws !== null || reconnectTimer !== null;
  if (!hadConnection && subs.size === 0) return;
  closeSocket();
  if (subs.size > 0) {
    connect();
  }
}

export const reconnectStomp = reconnectWithIdentity;

/** 订阅 destination，返回取消函数 */
export function subscribe(topic: string, cb: Callback): () => void {
  let set = subs.get(topic);
  const isFirstForTopic = !set;
  if (!set) {
    set = new Set();
    subs.set(topic, set);
  }
  set.add(cb);

  if (!ws && reconnectTimer === null) {
    connect();
  } else if (isFirstForTopic && ws?.readyState === WebSocket.OPEN) {
    sendFrame({ op: 'sub', dest: topic });
  }

  let active = true;
  return () => {
    if (!active) return;
    active = false;
    const currentSet = subs.get(topic);
    if (currentSet) {
      currentSet.delete(cb);
      if (currentSet.size === 0) {
        subs.delete(topic);
        sendFrame({ op: 'unsub', dest: topic });
      }
    }
    // 所有订阅者都走了，关闭连接
    if (subs.size === 0) {
      closeSocket();
    }
  };
}
